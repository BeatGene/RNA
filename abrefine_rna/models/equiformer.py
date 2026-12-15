"""Clean, decoupled EquiformerV2 backbone for ABRefine-RNA.

Supports both:
  - Paradigm R1 (All-atom RNA refinement)
  - Paradigm R2 (Backbone-centric RNA refinement with rigid-frame base reconstruction)

Key improvements over legacy RNA implementation:
  1. Faithful ABRefine separate embeddings (element + atom_name + residue_type) plus optional normalized RNA-FM & confidence projection.
  2. Configurable `max_radius` (9.0-12.0 A for R2, 6.0-9.0 A for R1) and `max_neighbors` (20-32 instead of 64).
  3. Equivariant SO(2) force/displacement head producing 3D coordinate shifts directly in FP32.
  4. Deterministic local frames (`init_edge_rot_mat`) and FP32 Wigner-D protection inherited from verified ops.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from abrefine_rna.constants import NUM_ATOM_NAME_TYPES, NUM_RNA_RESIDUE_TYPES
from .ops.edge_rot_mat import init_edge_rot_mat
from .ops.gaussian_rbf import GaussianRadialBasisLayer
from .ops.input_block import EdgeDegreeEmbedding
from .ops.layer_norm import get_normalization_layer
from .ops.module_list import ModuleListInfo
from .ops.so3 import (
    CoefficientMappingModule,
    SO3_Embedding,
    SO3_Grid,
    SO3_Rotation,
    checkpoint_so3,
)
from .ops.transformer_block import SO2EquivariantGraphAttention, TransBlockV2


_AVG_DEGREE = 23.395238876342773


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal + MLP continuous time embedding for explicit OT-CFM (t in [0, 1])."""

    def __init__(self, out_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        # Zero-init final layer so t=0/t=1 starts smoothly without perturbing pretrained scalar channels
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.hidden_dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half - 1))
        )
        args = t.float().reshape(-1, 1) * freqs.unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.hidden_dim:
            emb = torch.nn.functional.pad(emb, (0, self.hidden_dim - emb.shape[-1]))
        return self.mlp(emb)


class ABRefineRNAModel(nn.Module):
    """SE(3)-equivariant EquiformerV2 displacement predictor for RNA 3D structure refinement."""

    def __init__(
        self,
        num_layers: int = 4,
        sphere_channels: int = 72,
        attn_hidden_channels: int = 64,
        num_heads: int = 4,
        attn_alpha_channels: int = 32,
        attn_value_channels: int = 16,
        ffn_hidden_channels: int = 64,
        edge_channels: int = 32,
        lmax: int = 2,
        mmax: int = 2,
        grid_resolution: int = 14,
        max_radius: float = 9.0,
        num_distance_basis: int = 128,
        max_num_elements: int = 64,
        extra_node_dim: int = 0,
        extra_edge_dim: int = 0,
        alpha_drop: float = 0.1,
        drop_path_rate: float = 0.05,
        proj_drop: float = 0.0,
        norm_type: str = "layer_norm_sh",
        use_atom_edge_embedding: bool = True,
        share_atom_edge_embedding: bool = False,
        use_m_share_rad: bool = False,
        use_gate_act: bool = False,
        use_grid_mlp: bool = True,
        use_sep_s2_act: bool = True,
        checkpoint_blocks: bool = False,
        output_scale_init: float = 0.1,
        use_time_emb: bool = False,
    ) -> None:
        super().__init__()
        if lmax < 1:
            raise ValueError("lmax must be >= 1 for equivariant 3D displacement prediction")
        if not 0 <= mmax <= lmax:
            raise ValueError("mmax must satisfy 0 <= mmax <= lmax")

        self.num_layers = num_layers
        self.sphere_channels = sphere_channels
        self.max_radius = float(max_radius)
        self.lmax_list = [int(lmax)]
        self.mmax_list = [int(mmax)]
        self.grid_resolution = int(grid_resolution)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.use_atom_edge_embedding = bool(use_atom_edge_embedding)
        self.share_atom_edge_embedding = bool(share_atom_edge_embedding)
        self.block_use_atom_edge_embedding = (
            False if share_atom_edge_embedding else use_atom_edge_embedding
        )

        # Faithful ABRefine discrete embeddings (summed into sphere_channels)
        self.element_embedding = nn.Embedding(max_num_elements, sphere_channels)
        self.atom_name_embedding = nn.Embedding(NUM_ATOM_NAME_TYPES, sphere_channels)
        self.residue_embedding = nn.Embedding(NUM_RNA_RESIDUE_TYPES, sphere_channels)

        # Optional continuous node features (RNA-FM 640d, pLDDT, mobility, has_confidence mask)
        self.extra_node_proj = (
            nn.Sequential(
                nn.LayerNorm(extra_node_dim),
                nn.Linear(extra_node_dim, sphere_channels),
                nn.SiLU(),
                nn.Linear(sphere_channels, sphere_channels),
            )
            if extra_node_dim > 0
            else None
        )
        self.use_time_emb = bool(use_time_emb)
        self.time_emb = SinusoidalTimeEmbedding(sphere_channels) if self.use_time_emb else None

        # Radial basis expansion + optional edge feature fusion
        self.distance_expansion = GaussianRadialBasisLayer(
            num_basis=num_distance_basis, cutoff=self.max_radius
        )
        self.extra_edge_dim = int(extra_edge_dim)
        if self.extra_edge_dim > 0:
            self.edge_fuse = nn.Sequential(
                nn.Linear(num_distance_basis + self.extra_edge_dim, num_distance_basis),
                nn.SiLU(),
                nn.Linear(num_distance_basis, num_distance_basis),
            )
        else:
            self.edge_fuse = None

        self.edge_channels_list = [num_distance_basis, edge_channels, edge_channels]
        if self.share_atom_edge_embedding and self.use_atom_edge_embedding:
            self.source_embedding = nn.Embedding(max_num_elements, edge_channels)
            self.target_embedding = nn.Embedding(max_num_elements, edge_channels)
            self.edge_channels_list[0] += 2 * edge_channels
        else:
            self.source_embedding = None
            self.target_embedding = None

        # SO(3) rotation, coefficient mapping, and spherical grids
        self.SO3_rotation = nn.ModuleList([SO3_Rotation(lmax)])
        self.mappingReduced = CoefficientMappingModule(self.lmax_list, self.mmax_list)
        self.SO3_grid = ModuleListInfo(f"({lmax}, {lmax})")
        for l_idx in range(lmax + 1):
            so3_m = nn.ModuleList()
            for m_idx in range(lmax + 1):
                so3_m.append(
                    SO3_Grid(
                        l_idx,
                        m_idx,
                        resolution=self.grid_resolution,
                        normalization="component",
                    )
                )
            self.SO3_grid.append(so3_m)

        # Initial edge-degree spherical embedding
        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels=sphere_channels,
            lmax_list=self.lmax_list,
            mmax_list=self.mmax_list,
            SO3_rotation=self.SO3_rotation,
            mappingReduced=self.mappingReduced,
            max_num_elements=max_num_elements,
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=self.block_use_atom_edge_embedding,
            rescale_factor=_AVG_DEGREE,
        )

        # EquiformerV2 Transformer blocks
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(
                TransBlockV2(
                    sphere_channels=sphere_channels,
                    attn_hidden_channels=attn_hidden_channels,
                    num_heads=num_heads,
                    attn_alpha_channels=attn_alpha_channels,
                    attn_value_channels=attn_value_channels,
                    ffn_hidden_channels=ffn_hidden_channels,
                    output_channels=sphere_channels,
                    lmax_list=self.lmax_list,
                    mmax_list=self.mmax_list,
                    SO3_rotation=self.SO3_rotation,
                    mappingReduced=self.mappingReduced,
                    SO3_grid=self.SO3_grid,
                    max_num_elements=max_num_elements,
                    edge_channels_list=self.edge_channels_list,
                    use_atom_edge_embedding=self.block_use_atom_edge_embedding,
                    use_m_share_rad=use_m_share_rad,
                    attn_activation="silu",
                    use_s2_act_attn=False,
                    use_attn_renorm=True,
                    ffn_activation="silu",
                    use_gate_act=use_gate_act,
                    use_grid_mlp=use_grid_mlp,
                    use_sep_s2_act=use_sep_s2_act,
                    norm_type=norm_type,
                    alpha_drop=alpha_drop,
                    drop_path_rate=drop_path_rate,
                    proj_drop=proj_drop,
                )
            )

        self.norm = get_normalization_layer(norm_type, lmax=lmax, num_channels=sphere_channels)

        # Equivariant 3D displacement head (ABRefine force_block: outputs 1 channel of l=1 Cartesian vectors)
        self.disp_head = SO2EquivariantGraphAttention(
            sphere_channels=sphere_channels,
            hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            output_channels=1,
            lmax_list=self.lmax_list,
            mmax_list=self.mmax_list,
            SO3_rotation=self.SO3_rotation,
            mappingReduced=self.mappingReduced,
            SO3_grid=self.SO3_grid,
            max_num_elements=max_num_elements,
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=self.block_use_atom_edge_embedding,
            use_m_share_rad=use_m_share_rad,
            activation="silu",
            use_s2_act_attn=False,
            use_attn_renorm=True,
            use_gate_act=use_gate_act,
            use_sep_s2_act=use_sep_s2_act,
            alpha_drop=0.0,
        )
        # Learnable small initial output scale keeps initial step close to identity (prevents initial stereo blowup)
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale_init), dtype=torch.float32))

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear,)):
            nn.init.uniform_(m.weight, -1.0 / math.sqrt(m.in_features), 1.0 / math.sqrt(m.in_features))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(
        self,
        pos: torch.Tensor,
        atomic_numbers: torch.Tensor,
        atom_name_id: torch.Tensor,
        residue_type_id: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        extra_node_feat: Optional[torch.Tensor] = None,
        extra_edge_feat: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        return_scalar_feat: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Predict SE(3)-equivariant 3D displacement vectors `[N, 3]` in FP32.

        Note on e3nn l=1 ordering in EquiformerV2 `SO3_Embedding`:
        `embedding[:, 1:4, 0]` corresponds to `(y, z, x)` or `(x, y, z)` depending on `init_edge_rot_mat`;
        verified directly in unit tests (`test_core.py`) via exact 3D rotation checks!
        """
        src, dst = edge_index
        rel = pos[src] - pos[dst]
        dist = rel.norm(dim=-1)
        keep = dist > 1e-6
        edge_index = edge_index[:, keep]
        rel = rel[keep]
        dist = dist[keep]
        if edge_index.shape[1] == 0:
            raise ValueError("Graph has zero non-coincident edges")

        edge_rbf = self.distance_expansion(dist)
        if self.edge_fuse is not None:
            if extra_edge_feat is None:
                zeros = edge_rbf.new_zeros((edge_rbf.shape[0], self.extra_edge_dim))
                edge_feat = self.edge_fuse(torch.cat([edge_rbf, zeros], dim=-1))
            else:
                edge_feat = self.edge_fuse(torch.cat([edge_rbf, extra_edge_feat[keep]], dim=-1))
        else:
            edge_feat = edge_rbf

        if self.share_atom_edge_embedding and self.use_atom_edge_embedding:
            edge_feat = torch.cat(
                [
                    edge_feat,
                    self.source_embedding(atomic_numbers[edge_index[0]]),
                    self.target_embedding(atomic_numbers[edge_index[1]]),
                ],
                dim=-1,
            )

        rot_mat = init_edge_rot_mat(rel)
        for rot in self.SO3_rotation:
            rot.set_wigner(rot_mat)

        x = SO3_Embedding(
            len(atomic_numbers),
            self.lmax_list,
            self.sphere_channels,
            pos.device,
            pos.dtype,
        )
        scalar = (
            self.element_embedding(atomic_numbers.long())
            + self.atom_name_embedding(atom_name_id.long().clamp(0, NUM_ATOM_NAME_TYPES - 1))
            + self.residue_embedding(residue_type_id.long().clamp(0, NUM_RNA_RESIDUE_TYPES - 1))
        )
        if self.extra_node_proj is not None and extra_node_feat is not None:
            scalar = scalar + self.extra_node_proj(extra_node_feat)
        if self.time_emb is not None and t is not None:
            t_node = t[batch] if t.ndim == 1 and t.shape[0] != scalar.shape[0] else t.reshape(-1)
            if t_node.shape[0] == 1:
                t_node = t_node.expand(scalar.shape[0])
            scalar = scalar + self.time_emb(t_node).to(scalar.dtype)

        x.embedding[:, 0, :] = scalar
        x.embedding = x.embedding + self.edge_degree_embedding(
            atomic_numbers, edge_feat, edge_index
        ).embedding

        use_ckpt = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        for block in self.blocks:
            if use_ckpt:
                x = checkpoint_so3(block, x, self.SO3_rotation, atomic_numbers, edge_feat, edge_index, batch)
            else:
                x = block(x, atomic_numbers, edge_feat, edge_index, batch=batch)

        x.embedding = self.norm(x.embedding)
        scalar_out = x.embedding[:, 0, :].float()
        disp_so3 = self.disp_head(x, atomic_numbers, edge_feat, edge_index)
        # Extract l=1 vector output in FP32
        with torch.autocast(device_type=pos.device.type, enabled=False):
            disp_vec = disp_so3.embedding[:, 1:4, 0].float() * self.output_scale.float()
        if return_scalar_feat:
            return disp_vec, scalar_out
        return disp_vec
