"""Clean SE(3)-equivariant TorchMD-Net Equivariant Transformer backbone for Phase 3.4 & Phase 5 comparison.

Matches `ABRefineRNAModel` interface and parameter budget (~2.2M params) under identical
embeddings, extra node features (RNA-FM + pLDDT), dynamic radius graph, and loss functions.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn

from abrefine_rna.constants import NUM_ATOM_NAME_TYPES, NUM_RNA_RESIDUE_TYPES
from .ops.gaussian_rbf import GaussianRadialBasisLayer


class _CosineCutoff(nn.Module):
    def __init__(self, cutoff: float) -> None:
        super().__init__()
        self.cutoff = float(cutoff)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        cut = 0.5 * (torch.cos(dist * math.pi / self.cutoff) + 1.0)
        return cut * (dist < self.cutoff).to(cut.dtype)


class _ETAttentionLayer(nn.Module):
    """Standard TorchMD-Net Equivariant Multi-Head Attention + Scalar-Vector Gated Update."""

    def __init__(
        self,
        hidden_channels: int = 160,
        num_heads: int = 8,
        num_rbf: int = 128,
        cutoff: float = 6.0,
    ) -> None:
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads

        self.layernorm = nn.LayerNorm(hidden_channels)
        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        self.dk_proj = nn.Linear(num_rbf, hidden_channels)
        self.dv_proj = nn.Linear(num_rbf, hidden_channels * 3)
        self.cutoff = _CosineCutoff(cutoff)

        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        self.vec_proj = nn.Linear(hidden_channels, hidden_channels * 3, bias=False)
        self.act = nn.SiLU()

    def forward(
        self,
        x: torch.Tensor,
        vec: torch.Tensor,
        edge_index: torch.Tensor,
        edge_dist: torch.Tensor,
        edge_rbf: torch.Tensor,
        edge_dir: torch.Tensor,
    ):
        src, dst = edge_index[0], edge_index[1]
        n = x.shape[0]
        h = self.layernorm(x)

        q = self.q_proj(h).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(n, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(n, self.num_heads, self.head_dim * 3)

        dk = self.act(self.dk_proj(edge_rbf)).view(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(edge_rbf)).view(-1, self.num_heads, self.head_dim * 3)
        cut = self.cutoff(edge_dist).view(-1, 1, 1)

        # Edge attention weights
        attn = self.act((q[dst] * k[src] * dk).sum(dim=-1, keepdim=True)) * cut  # [E, H, 1]
        val = (v[src] * dv).view(-1, self.hidden_channels * 3)
        val_x, val_vec1, val_vec2 = torch.split(val, self.hidden_channels, dim=-1)

        attn_flat = attn.repeat(1, 1, self.head_dim).reshape(-1, self.hidden_channels)
        msg_x = val_x * attn_flat
        msg_vec = (
            vec[src] * val_vec1.unsqueeze(1)
            + val_vec2.unsqueeze(1) * edge_dir.unsqueeze(-1)
        ) * attn_flat.unsqueeze(1)

        # Aggregate to dst (FP32 accumulation for stability)
        agg_x = torch.zeros((n, self.hidden_channels), dtype=torch.float32, device=x.device)
        agg_x.index_add_(0, dst, msg_x.float())
        agg_vec = torch.zeros((n, 3, self.hidden_channels), dtype=torch.float32, device=x.device)
        agg_vec.index_add_(0, dst, msg_vec.float())
        agg_x = agg_x.to(x.dtype)
        agg_vec = agg_vec.to(vec.dtype)

        # Equivariant scalar-vector mixing (TorchMD-Net gated residual)
        vec_mix = self.vec_proj(vec)
        vec1, vec2, vec3 = torch.split(vec_mix, self.hidden_channels, dim=-1)
        vec_dot = (vec1 * vec2).sum(dim=1)  # [N, C] SO(3)-invariant inner product

        o1, o2, o3 = torch.split(self.o_proj(agg_x), self.hidden_channels, dim=-1)
        dx = vec_dot * o2 + o3
        dvec = vec3 * o1.unsqueeze(1) + agg_vec
        return x + dx, vec + dvec


class TorchMDNetRNAModel(nn.Module):
    """SE(3)-equivariant TorchMD-Net displacement predictor matching `ABRefineRNAModel` API."""

    def __init__(
        self,
        num_layers: int = 5,
        hidden_channels: int = 160,
        num_heads: int = 8,
        max_radius: float = 6.0,
        num_distance_basis: int = 128,
        max_num_elements: int = 64,
        extra_node_dim: int = 0,
        output_scale_init: float = 0.05,
    ) -> None:
        super().__init__()
        self.max_radius = float(max_radius)
        self.hidden_channels = int(hidden_channels)

        self.element_embedding = nn.Embedding(max_num_elements, hidden_channels)
        self.atom_name_embedding = nn.Embedding(NUM_ATOM_NAME_TYPES, hidden_channels)
        self.residue_embedding = nn.Embedding(NUM_RNA_RESIDUE_TYPES, hidden_channels)
        self.extra_node_proj = (
            nn.Sequential(
                nn.LayerNorm(extra_node_dim),
                nn.Linear(extra_node_dim, hidden_channels),
                nn.SiLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            if extra_node_dim > 0
            else None
        )
        self.distance_expansion = GaussianRadialBasisLayer(
            num_basis=num_distance_basis, cutoff=self.max_radius
        )
        self.layers = nn.ModuleList(
            [
                _ETAttentionLayer(
                    hidden_channels=hidden_channels,
                    num_heads=num_heads,
                    num_rbf=num_distance_basis,
                    cutoff=self.max_radius,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_channels)
        self.out_scalar = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.out_vec = nn.Linear(hidden_channels, 1, bias=False)
        self.output_scale = nn.Parameter(torch.tensor(float(output_scale_init), dtype=torch.float32))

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
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        rel = (pos[dst] - pos[src]).float()
        dist = torch.sqrt((rel * rel).sum(dim=-1) + 1e-8)
        edge_dir = rel / dist.unsqueeze(-1).clamp_min(1e-6)
        edge_rbf = self.distance_expansion(dist)

        x = (
            self.element_embedding(atomic_numbers.long().clamp(0, 63))
            + self.atom_name_embedding(atom_name_id.long().clamp(0, NUM_ATOM_NAME_TYPES - 1))
            + self.residue_embedding(residue_type_id.long().clamp(0, NUM_RNA_RESIDUE_TYPES - 1))
        )
        if self.extra_node_proj is not None and extra_node_feat is not None and extra_node_feat.numel() > 0:
            x = x + self.extra_node_proj(extra_node_feat.to(x.dtype))

        vec = torch.zeros((pos.shape[0], 3, self.hidden_channels), dtype=x.dtype, device=pos.device)
        for layer in self.layers:
            x, vec = layer(x, vec, edge_index, dist.to(x.dtype), edge_rbf.to(x.dtype), edge_dir.to(x.dtype))

        gate = self.out_scalar(self.out_norm(x)).unsqueeze(1)  # [N, 1, C]
        disp = self.out_vec(vec * gate).squeeze(-1).float() * self.output_scale.float()
        return disp
