"""SE(3)-invariant Local Pairwise Distance Loss (lDDT-direct / FAPE-lite) for RNA refinement.

Why this is essential for single-chain RNA:
  - Global Kabsch coordinate displacement `pos_gt - pos_pred` has huge variance on misfolded
    (>10 A RMSD) single-chain RNAs when viewed through a 9-12 A local radius graph.
  - Pairwise inter-residue distances within the OST lDDT inclusion radius (15.0 A) are 100%
    SE(3)-invariant, low-variance, and directly optimize local base-stacking, helical geometry,
    tertiary contacts, and OST lDDT across all RMSD regimes (<2 A to >20 A).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

try:
    from torch_cluster import radius_graph
except ImportError:
    radius_graph = None


class RNALocalDistanceLoss(nn.Module):
    """Vectorized FP32 SE(3)-invariant local pairwise distance loss aligned with OST lDDT."""

    def __init__(
        self,
        cutoff: float = 15.0,
        init_cutoff: float = 12.0,
        max_neighbors_gt: int = 48,
        max_neighbors_init: int = 24,
        smooth_l1_beta: float = 0.5,
        max_err_clamp: float = 5.0,
        w_l1: float = 0.5,
        w_lddt_surrogate: float = 1.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.cutoff = float(cutoff)
        self.init_cutoff = float(init_cutoff)
        self.max_neighbors_gt = int(max_neighbors_gt)
        self.max_neighbors_init = int(max_neighbors_init)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.max_err_clamp = float(max_err_clamp)
        self.w_l1 = float(w_l1)
        self.w_lddt_surrogate = float(w_lddt_surrogate)
        self.eps = float(eps)
        self.register_buffer("lddt_thresholds", torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float32))

    def _build_inter_res_pairs(
        self,
        pos_gt: torch.Tensor,
        pos_init: Optional[torch.Tensor],
        res_idx: torch.Tensor,
        batch: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build deduplicated inter-residue local atom pairs `(u, v)` with `u < v`."""
        if radius_graph is None:
            raise RuntimeError("torch_cluster.radius_graph is required for RNALocalDistanceLoss")
        valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
        if valid_idx.numel() < 2:
            empty = torch.empty((0,), dtype=torch.long, device=pos_gt.device)
            return empty, empty

        b_v = batch[valid_idx]
        edges_gt = radius_graph(
            pos_gt[valid_idx].detach().float(),
            r=self.cutoff,
            batch=b_v,
            loop=False,
            max_num_neighbors=self.max_neighbors_gt,
        )
        edge_list = [edges_gt]
        if pos_init is not None and self.max_neighbors_init > 0:
            edges_init = radius_graph(
                pos_init[valid_idx].detach().float(),
                r=self.init_cutoff,
                batch=b_v,
                loop=False,
                max_num_neighbors=self.max_neighbors_init,
            )
            edge_list.append(edges_init)

        edges = torch.cat(edge_list, dim=1) if len(edge_list) > 1 else edge_list[0]
        if edges.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=pos_gt.device)
            return empty, empty

        # Map back to original atom indices and canonicalize u < v
        u = valid_idx[edges[0]]
        v = valid_idx[edges[1]]
        a = torch.minimum(u, v)
        b = torch.maximum(u, v)

        # Skip intra-residue pairs (handled rigidly by RNARigidBodyLoss)
        inter_res = res_idx[a] != res_idx[b]
        a = a[inter_res]
        b = b[inter_res]
        if a.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=pos_gt.device)
            return empty, empty

        # Deduplicate via 1D hash
        n = int(pos_gt.shape[0]) + 1
        keys = a.long() * n + b.long()
        uniq = torch.unique(keys)
        src = torch.div(uniq, n, rounding_mode="floor")
        dst = uniq - src * n
        return src, dst

    def forward(
        self,
        pos_pred_ref: torch.Tensor,
        pos_gt: torch.Tensor,
        target_mask: torch.Tensor,
        residue_index: torch.Tensor,
        batch: torch.Tensor,
        pos_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute graph-averaged local distance loss in FP32."""
        device = pos_pred_ref.device
        with torch.autocast(device_type=device.type, enabled=False):
            p = pos_pred_ref.float()
            g = pos_gt.float()
            mask = target_mask.bool().reshape(-1)
            src, dst = self._build_inter_res_pairs(g, pos_init, residue_index.long(), batch.long(), mask)
            if src.numel() == 0:
                zero = p.sum() * 0.0
                return zero, {"dist_total": zero.detach(), "dist_l1": zero.detach(), "dist_lddt": zero.detach()}

            d_gt = torch.sqrt(((g[src] - g[dst]) ** 2).sum(dim=-1) + 1e-4)
            d_pr = torch.sqrt(((p[src] - p[dst]) ** 2).sum(dim=-1) + 1e-4)
            # C1-smooth absolute error (zero NaN gradient at d_pr == d_gt)
            diff_d = d_pr - d_gt
            abs_err = torch.sqrt(diff_d * diff_d + 1e-4) - 1e-2
            abs_err = abs_err.clamp_min(0.0)

            # 1. Clamped Smooth-L1 (robust to >10 A global domain misfolds)
            beta = self.smooth_l1_beta
            sl1 = torch.where(abs_err < beta, 0.5 * (abs_err * abs_err) / beta, abs_err - 0.5 * beta)
            # Soft log compression above max_err_clamp so gradients stay smooth & bounded
            c = self.max_err_clamp
            sl1_clamped = torch.where(sl1 <= c, sl1, c + torch.log1p(sl1 - c))

            # 2. Smooth multi-threshold lDDT surrogate across OST thresholds [0.5, 1.0, 2.0, 4.0] A
            #    f_t(e) = e^2 / (e^2 + t^2) in [0, 1): zero gradient at e=0, strongest in [0.2, 4.0] A, saturates smoothly!
            e_sq = abs_err.unsqueeze(-1) ** 2  # [E, 1]
            t_sq = (self.lddt_thresholds.to(device=device) ** 2).unsqueeze(0)  # [1, 4]
            lddt_err = (e_sq / (e_sq + t_sq)).mean(dim=-1)  # [E] in [0, 1)

            per_edge = self.w_l1 * sl1_clamped + self.w_lddt_surrogate * lddt_err

            # Per-graph mean so short and long RNAs contribute equally
            edge_batch = batch[src]
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
            num = per_edge.new_zeros(num_graphs)
            den = per_edge.new_zeros(num_graphs)
            num.index_add_(0, edge_batch, per_edge)
            den.index_add_(0, edge_batch, torch.ones_like(per_edge))
            valid_g = den > 0.5
            if not valid_g.any():
                zero = p.sum() * 0.0
                return zero, {"dist_total": zero.detach(), "dist_l1": zero.detach(), "dist_lddt": zero.detach()}

            total = (num[valid_g] / den[valid_g]).mean()

            # Diagnostics
            num_l1 = per_edge.new_zeros(num_graphs)
            num_ld = per_edge.new_zeros(num_graphs)
            num_l1.index_add_(0, edge_batch, sl1_clamped.detach())
            num_ld.index_add_(0, edge_batch, lddt_err.detach())
            return total, {
                "dist_total": total.detach(),
                "dist_l1": (num_l1[valid_g] / den[valid_g]).mean(),
                "dist_lddt": (num_ld[valid_g] / den[valid_g]).mean(),
            }
