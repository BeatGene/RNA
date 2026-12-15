"""N5: Hierarchical Dual-Scale SE(3)-Equivariant Graph Backbone (`HierarchicalABRefineRNAModel`).

Couples:
  1. Micro-scale all-atom EquiformerV2 (`6.0 A / k=24`, l=2 spherical harmonics) for local chemical geometry.
  2. Meso-scale residue-level C4' equivariant graph (`15-30 A` spatial neighbors + sequence edges `|i-j| <= 4`
     + SE(3)-invariant base-pairing geometry contact edges) for long-range stem/loop & tertiary coordination.

Strictly SE(3)-equivariant by construction:
  - Meso scalar messages depend only on SE(3)-invariant pairwise C4' distances, relative sequence offsets,
    and SE(3)-invariant base-ring centroid/coplanarity indicators.
  - Meso l=1 vector messages are linear combinations of unit inter-residue displacement vectors weighted by
    SE(3)-invariant attention coefficients, and broadcast to atomic l=1 channels via learned scalar gates.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from abrefine_rna.constants import ATOM_NAME_TO_ID, NUM_ATOM_NAME_TYPES, NUM_RNA_RESIDUE_TYPES
from .equiformer import SinusoidalTimeEmbedding, _AVG_DEGREE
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

ID_C4 = ATOM_NAME_TO_ID["C4'"]
ID_C2 = ATOM_NAME_TO_ID["C2"]
ID_C4_BASE = ATOM_NAME_TO_ID["C4"]
ID_C6 = ATOM_NAME_TO_ID["C6"]


def _compute_residue_centers_and_normals(
    pos: torch.Tensor,
    atom_name_id: torch.Tensor,
    residue_index: torch.Tensor,
    num_residues: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract per-residue C4' coordinates (fallback: residue centroid) and base-plane unit normals.

    Returns:
      - res_pos: [R, 3] C4' coordinate (or residue centroid if C4' missing)
      - base_center: [R, 3] base ring centroid (C2/C4/C6 mean)
      - base_normal: [R, 3] unit normal of base ring (0 if incomplete)
      - has_base: [R] bool mask
    """
    device = pos.device
    pos_f = pos.float()
    ridx = residue_index.long()

    # Fallback residue centroid
    counts = torch.zeros(num_residues, device=device, dtype=torch.float32)
    counts.scatter_add_(0, ridx, torch.ones_like(ridx, dtype=torch.float32))
    res_centroid = torch.zeros(num_residues, 3, device=device, dtype=torch.float32)
    res_centroid.scatter_add_(0, ridx.unsqueeze(-1).expand(-1, 3), pos_f)
    res_centroid = res_centroid / counts.clamp_min(1.0).unsqueeze(-1)

    # Prefer C4' coordinates when present
    res_pos = res_centroid.clone()
    is_c4 = atom_name_id == ID_C4
    if is_c4.any():
        res_pos[ridx[is_c4]] = pos_f[is_c4]

    # Base plane from (C2, C4, C6) present in all canonical bases A/C/G/U
    p_c2 = torch.zeros(num_residues, 3, device=device, dtype=torch.float32)
    p_c4 = torch.zeros(num_residues, 3, device=device, dtype=torch.float32)
    p_c6 = torch.zeros(num_residues, 3, device=device, dtype=torch.float32)
    m_c2 = torch.zeros(num_residues, device=device, dtype=torch.bool)
    m_c4 = torch.zeros(num_residues, device=device, dtype=torch.bool)
    m_c6 = torch.zeros(num_residues, device=device, dtype=torch.bool)

    for aid_val, p_buf, m_buf in ((ID_C2, p_c2, m_c2), (ID_C4_BASE, p_c4, m_c4), (ID_C6, p_c6, m_c6)):
        sel = atom_name_id == aid_val
        if sel.any():
            p_buf[ridx[sel]] = pos_f[sel]
            m_buf[ridx[sel]] = True

    has_base = m_c2 & m_c4 & m_c6
    base_center = (p_c2 + p_c4 + p_c6) / 3.0
    cross = torch.cross(p_c4 - p_c2, p_c6 - p_c2, dim=-1)
    normal = F.normalize(cross, dim=-1, eps=1e-6)
    normal = torch.where(has_base.unsqueeze(-1), normal, torch.zeros_like(normal))
    return res_pos, base_center, normal, has_base


def build_meso_residue_graph(
    res_pos: torch.Tensor,
    base_center: torch.Tensor,
    base_normal: torch.Tensor,
    has_base: torch.Tensor,
    res_batch: torch.Tensor,
    spatial_radius: float = 24.0,
    max_spatial_neighbors: int = 24,
    seq_window: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build residue-level meso graph edges per batch item.

    Edge types combined:
      1. Spatial C4' k-NN within `spatial_radius` (15-30 A)
      2. Sequence neighbors `1 <= |i - j| <= seq_window`
      3. Geometric base-pairing/stacking contact edges (base centroid 3.0-12.5 A & |cos(n_i, n_j)| > 0.65)

    Returns:
      - meso_edge_index: [2, E_m] (src, dst)
      - meso_rel_unit: [E_m, 3] unit vector (res_pos[src] - res_pos[dst]) / dist
      - meso_dist: [E_m] scalar distance
      - meso_edge_flags: [E_m, 4] SE(3)-invariant edge attributes:
          [signed_seq_offset_norm, is_seq_edge, is_base_pair_prior, coplanarity_abs_cos]
    """
    device = res_pos.device
    n_res = res_pos.shape[0]
    if n_res < 2:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0, 4), dtype=torch.float32, device=device),
        )

    all_src, all_dst, all_flags = [], [], []
    uniq_b = torch.unique(res_batch)
    for b_id in uniq_b:
        idx = (res_batch == b_id).nonzero(as_tuple=False).squeeze(-1)
        L = idx.shape[0]
        if L < 2:
            continue
        p = res_pos[idx]  # [L, 3]
        bc = base_center[idx]
        bn = base_normal[idx]
        hb = has_base[idx]

        dmat = torch.cdist(p, p)  # [L, L]
        eye = torch.eye(L, dtype=torch.bool, device=device)

        # 1. Sequence edges
        arange_l = torch.arange(L, device=device)
        seq_diff = arange_l.unsqueeze(1) - arange_l.unsqueeze(0)  # i - j
        seq_abs = seq_diff.abs()
        seq_mask = (seq_abs >= 1) & (seq_abs <= seq_window)

        # 2. Spatial k-NN within spatial_radius
        k = min(max_spatial_neighbors, L - 1)
        d_masked = dmat.masked_fill(eye, 1e6)
        _, knn_idx = torch.topk(d_masked, k=k, dim=1, largest=False)
        spatial_mask = torch.zeros((L, L), dtype=torch.bool, device=device)
        spatial_mask.scatter_(1, knn_idx, True)
        spatial_mask = spatial_mask & (dmat <= spatial_radius) & (~eye)

        # 3. Geometric base-pairing / contact prior (SE(3)-invariant)
        d_base = torch.cdist(bc, bc)
        coplanarity = (bn @ bn.T).abs().clamp(0.0, 1.0)
        both_base = hb.unsqueeze(1) & hb.unsqueeze(0)
        bp_mask = (
            both_base
            & (seq_abs >= 3)
            & (d_base >= 3.0)
            & (d_base <= 12.5)
            & (coplanarity >= 0.65)
        )

        adj = seq_mask | spatial_mask | bp_mask
        src_l, dst_l = adj.nonzero(as_tuple=True)
        if src_l.numel() == 0:
            continue

        seq_norm = seq_diff[src_l, dst_l].float().clamp(-16.0, 16.0) / 16.0
        f_seq = seq_mask[src_l, dst_l].float()
        f_bp = bp_mask[src_l, dst_l].float()
        f_cop = torch.where(both_base[src_l, dst_l], coplanarity[src_l, dst_l], torch.zeros_like(f_bp))
        flags = torch.stack([seq_norm, f_seq, f_bp, f_cop], dim=-1)

        all_src.append(idx[src_l])
        all_dst.append(idx[dst_l])
        all_flags.append(flags)

    if not all_src:
        return (
            torch.empty((2, 0), dtype=torch.long, device=device),
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0, 4), dtype=torch.float32, device=device),
        )

    src = torch.cat(all_src, dim=0)
    dst = torch.cat(all_dst, dim=0)
    flags = torch.cat(all_flags, dim=0)
    rel = res_pos[src] - res_pos[dst]
    dist = rel.norm(dim=-1).clamp_min(1e-6)
    rel_unit = rel / dist.unsqueeze(-1)
    return torch.stack([src, dst], dim=0), rel_unit, dist, flags


class MesoResidueEquivariantBlock(nn.Module):
    """Lightweight SE(3)-equivariant residue-level message passing block with bidirectional micro coupling."""

    def __init__(
        self,
        sphere_channels: int,
        meso_channels: int = 64,
        num_heads: int = 4,
        spatial_radius: float = 24.0,
        num_rbf: int = 32,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.meso_channels = meso_channels
        self.num_heads = num_heads
        self.head_dim = meso_channels // num_heads

        self.micro_to_meso = nn.Sequential(
            nn.LayerNorm(sphere_channels),
            nn.Linear(sphere_channels, meso_channels),
            nn.SiLU(),
        )
        self.rbf = GaussianRadialBasisLayer(num_basis=num_rbf, cutoff=spatial_radius)
        self.edge_mlp = nn.Sequential(
            nn.Linear(num_rbf + 4, meso_channels),
            nn.SiLU(),
            nn.Linear(meso_channels, meso_channels),
        )

        self.q_proj = nn.Linear(meso_channels, meso_channels)
        self.k_proj = nn.Linear(meso_channels, meso_channels)
        self.v_proj = nn.Linear(meso_channels, meso_channels)
        self.e_proj = nn.Linear(meso_channels, meso_channels)
        self.vec_gate = nn.Linear(meso_channels, sphere_channels)

        self.out_scalar = nn.Sequential(
            nn.LayerNorm(meso_channels),
            nn.Linear(meso_channels, sphere_channels),
            nn.SiLU(),
            nn.Linear(sphere_channels, sphere_channels),
        )
        # Small non-zero residual init avoids zero*zero gradient deadlock while keeping initial steps smooth
        nn.init.normal_(self.out_scalar[-1].weight, std=1e-2)
        nn.init.zeros_(self.out_scalar[-1].bias)
        nn.init.normal_(self.vec_gate.weight, std=2e-2)
        nn.init.zeros_(self.vec_gate.bias)

        self.l1_scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(
        self,
        atom_scalar: torch.Tensor,
        residue_index: torch.Tensor,
        num_residues: int,
        meso_edge_index: torch.Tensor,
        meso_rel_unit: torch.Tensor,
        meso_dist: torch.Tensor,
        meso_edge_flags: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute atomic scalar delta [N, C] and SE(3)-equivariant atomic l=1 vector delta [N, 3, C]."""
        with torch.autocast(device_type=atom_scalar.device.type, enabled=False):
            s_in = atom_scalar.float()
            ridx = residue_index.long()
            device = s_in.device

            if meso_edge_index.numel() == 0 or num_residues < 2:
                return torch.zeros_like(s_in), torch.zeros(s_in.shape[0], 3, s_in.shape[1], device=device)

            # 1. Micro -> Meso pooling (mean over atoms in each residue)
            counts = torch.zeros(num_residues, device=device, dtype=torch.float32)
            counts.scatter_add_(0, ridx, torch.ones_like(ridx, dtype=torch.float32))
            h_res = torch.zeros(num_residues, s_in.shape[1], device=device, dtype=torch.float32)
            h_res.scatter_add_(0, ridx.unsqueeze(-1).expand(-1, s_in.shape[1]), s_in)
            h_res = h_res / counts.clamp_min(1.0).unsqueeze(-1)
            h = self.micro_to_meso(h_res)  # [R, M]

            # 2. Multi-head edge-aware attention on residue graph
            src, dst = meso_edge_index[0], meso_edge_index[1]
            e_feat = self.edge_mlp(torch.cat([self.rbf(meso_dist), meso_edge_flags], dim=-1))  # [E, M]

            q = self.q_proj(h[dst]).view(-1, self.num_heads, self.head_dim)
            k = (self.k_proj(h[src]) + self.e_proj(e_feat)).view(-1, self.num_heads, self.head_dim)
            v = (self.v_proj(h[src]) * torch.sigmoid(e_feat)).view(-1, self.num_heads, self.head_dim)

            logits = (q * k).sum(dim=-1) / math.sqrt(float(self.head_dim))  # [E, H]
            # Numerically stable segmented softmax per destination residue
            max_per_dst = torch.full((num_residues, self.num_heads), -1e9, device=device)
            max_per_dst.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, self.num_heads), logits, reduce="amax", include_self=True)
            exp_w = torch.exp((logits - max_per_dst[dst]).clamp(-30.0, 0.0))
            sum_w = torch.zeros(num_residues, self.num_heads, device=device)
            sum_w.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.num_heads), exp_w)
            alpha = exp_w / sum_w[dst].clamp_min(1e-8)  # [E, H]

            msg_s = (alpha.unsqueeze(-1) * v).reshape(-1, self.meso_channels)  # [E, M]
            agg_s = torch.zeros(num_residues, self.meso_channels, device=device)
            agg_s.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.meso_channels), msg_s)

            # 3. Equivariant l=1 vector message: weighted sum of unit inter-residue direction vectors
            # alpha_mean: [E, 1], gate: [E, C], rel_unit: [E, 3] -> [E, 3, C]
            alpha_mean = alpha.mean(dim=-1, keepdim=True)
            v_weights = alpha_mean * torch.tanh(self.vec_gate(msg_s))  # [E, C] (strictly SE(3)-invariant)
            msg_vec = meso_rel_unit.unsqueeze(-1) * v_weights.unsqueeze(1)  # [E, 3, C]
            agg_vec = torch.zeros(num_residues, 3, self.sphere_channels, device=device)
            agg_vec.scatter_add_(0, dst.view(-1, 1, 1).expand(-1, 3, self.sphere_channels), msg_vec)

            # 4. Meso -> Micro broadcast
            res_scalar_delta = self.out_scalar(agg_s)  # [R, C]
            atom_scalar_delta = res_scalar_delta[ridx]
            atom_vec_delta = (agg_vec[ridx] * self.l1_scale).to(torch.float32)
            return atom_scalar_delta, atom_vec_delta


class HierarchicalABRefineRNAModel(nn.Module):
    """Dual-scale SE(3)-equivariant EquiformerV2 + Meso C4' Residue Graph backbone (N5)."""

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
        grid_resolution: int = 12,
        max_radius: float = 6.0,
        meso_radius: float = 24.0,
        meso_max_neighbors: int = 24,
        meso_channels: int = 64,
        num_distance_basis: int = 128,
        max_num_elements: int = 64,
        extra_node_dim: int = 0,
        extra_edge_dim: int = 0,
        alpha_drop: float = 0.1,
        drop_path_rate: float = 0.05,
        proj_drop: float = 0.0,
        norm_type: str = "layer_norm_sh",
        checkpoint_blocks: bool = False,
        output_scale_init: float = 0.02,
        use_time_emb: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.sphere_channels = sphere_channels
        self.max_radius = float(max_radius)
        self.meso_radius = float(meso_radius)
        self.meso_max_neighbors = int(meso_max_neighbors)
        self.lmax_list = [int(lmax)]
        self.mmax_list = [int(mmax)]
        self.grid_resolution = int(grid_resolution)
        self.checkpoint_blocks = bool(checkpoint_blocks)

        self.element_embedding = nn.Embedding(max_num_elements, sphere_channels)
        self.atom_name_embedding = nn.Embedding(NUM_ATOM_NAME_TYPES, sphere_channels)
        self.residue_embedding = nn.Embedding(NUM_RNA_RESIDUE_TYPES, sphere_channels)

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

        self.distance_expansion = GaussianRadialBasisLayer(num_basis=num_distance_basis, cutoff=self.max_radius)
        self.extra_edge_dim = int(extra_edge_dim)
        self.edge_fuse = (
            nn.Sequential(
                nn.Linear(num_distance_basis + self.extra_edge_dim, num_distance_basis),
                nn.SiLU(),
                nn.Linear(num_distance_basis, num_distance_basis),
            )
            if self.extra_edge_dim > 0
            else None
        )
        self.edge_channels_list = [num_distance_basis, edge_channels, edge_channels]

        self.SO3_rotation = nn.ModuleList([SO3_Rotation(lmax)])
        self.mappingReduced = CoefficientMappingModule(self.lmax_list, self.mmax_list)
        self.SO3_grid = ModuleListInfo(f"({lmax}, {lmax})")
        for l_idx in range(lmax + 1):
            so3_m = nn.ModuleList()
            for m_idx in range(lmax + 1):
                so3_m.append(SO3_Grid(l_idx, m_idx, resolution=self.grid_resolution, normalization="component"))
            self.SO3_grid.append(so3_m)

        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels=sphere_channels,
            lmax_list=self.lmax_list,
            mmax_list=self.mmax_list,
            SO3_rotation=self.SO3_rotation,
            mappingReduced=self.mappingReduced,
            max_num_elements=max_num_elements,
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=True,
            rescale_factor=_AVG_DEGREE,
        )

        self.blocks = nn.ModuleList()
        self.meso_blocks = nn.ModuleList()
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
                    use_atom_edge_embedding=True,
                    use_m_share_rad=False,
                    attn_activation="silu",
                    use_s2_act_attn=False,
                    use_attn_renorm=True,
                    ffn_activation="silu",
                    use_gate_act=False,
                    use_grid_mlp=True,
                    use_sep_s2_act=True,
                    norm_type=norm_type,
                    alpha_drop=alpha_drop,
                    drop_path_rate=drop_path_rate,
                    proj_drop=proj_drop,
                )
            )
            self.meso_blocks.append(
                MesoResidueEquivariantBlock(
                    sphere_channels=sphere_channels,
                    meso_channels=meso_channels,
                    num_heads=num_heads,
                    spatial_radius=self.meso_radius,
                )
            )

        self.norm = get_normalization_layer(norm_type, lmax=lmax, num_channels=sphere_channels)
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
            use_atom_edge_embedding=True,
            use_m_share_rad=False,
            activation="silu",
            use_s2_act_attn=False,
            use_attn_renorm=True,
            use_gate_act=False,
            use_sep_s2_act=True,
            alpha_drop=0.0,
        )
        # Additional meso-scale equivariant vector residual readout (guaranteed exact (x, y, z) alignment)
        self.meso_disp_proj = nn.Linear(sphere_channels, 1, bias=False)
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale_init), dtype=torch.float32))

        self.apply(self._init_weights)
        # Re-apply gentle residual scale after generic init (keeps meso gradient alive from step 1!)
        nn.init.normal_(self.meso_disp_proj.weight, std=2e-2)
        for mb in self.meso_blocks:
            nn.init.normal_(mb.out_scalar[-1].weight, std=1e-2)
            nn.init.zeros_(mb.out_scalar[-1].bias)
            nn.init.normal_(mb.vec_gate.weight, std=2e-2)
            nn.init.zeros_(mb.vec_gate.bias)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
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
        residue_index: Optional[torch.Tensor] = None,
        res_batch: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
        return_scalar_feat: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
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

        rot_mat = init_edge_rot_mat(rel)
        for rot in self.SO3_rotation:
            rot.set_wigner(rot_mat)

        # Build meso residue graph once per forward pass
        use_meso = residue_index is not None and residue_index.numel() == pos.shape[0]
        if use_meso:
            ridx = residue_index.long()
            num_residues = int(ridx.max().item()) + 1
            if res_batch is None:
                res_batch = torch.zeros(num_residues, dtype=torch.long, device=pos.device)
                res_batch[ridx] = batch
            res_pos, base_center, base_normal, has_base = _compute_residue_centers_and_normals(
                pos, atom_name_id, ridx, num_residues
            )
            meso_ei, meso_rel_unit, meso_dist, meso_flags = build_meso_residue_graph(
                res_pos, base_center, base_normal, has_base, res_batch,
                spatial_radius=self.meso_radius, max_spatial_neighbors=self.meso_max_neighbors,
            )

        x = SO3_Embedding(len(atomic_numbers), self.lmax_list, self.sphere_channels, pos.device, pos.dtype)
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
        x.embedding = x.embedding + self.edge_degree_embedding(atomic_numbers, edge_feat, edge_index).embedding

        use_ckpt = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        meso_vec_accum = torch.zeros(pos.shape[0], 3, self.sphere_channels, device=pos.device, dtype=torch.float32)

        for block, meso_block in zip(self.blocks, self.meso_blocks):
            if use_ckpt:
                x = checkpoint_so3(block, x, self.SO3_rotation, atomic_numbers, edge_feat, edge_index, batch)
            else:
                x = block(x, atomic_numbers, edge_feat, edge_index, batch=batch)
            if use_meso:
                d_s, d_v = meso_block(
                    x.embedding[:, 0, :], ridx, num_residues, meso_ei, meso_rel_unit, meso_dist, meso_flags
                )
                # Inject SE(3)-invariant scalar coupling directly into l=0 channel of EquiformerV2
                x.embedding = x.embedding.clone()
                x.embedding[:, 0, :] = x.embedding[:, 0, :] + d_s.to(x.embedding.dtype)
                # Accumulate strictly SE(3)-equivariant meso l=1 vector field in Cartesian (x, y, z)
                meso_vec_accum = meso_vec_accum + d_v

        x.embedding = self.norm(x.embedding)
        scalar_out = x.embedding[:, 0, :].float()
        disp_so3 = self.disp_head(x, atomic_numbers, edge_feat, edge_index)
        with torch.autocast(device_type=pos.device.type, enabled=False):
            micro_disp = disp_so3.embedding[:, 1:4, 0].float()
            meso_disp = self.meso_disp_proj(meso_vec_accum).squeeze(-1).float()  # [N, 3]
            disp_vec = (micro_disp + meso_disp) * self.output_scale.float()
        if return_scalar_feat:
            return disp_vec, scalar_out
        return disp_vec
