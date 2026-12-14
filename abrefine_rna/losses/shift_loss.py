"""Faithful ABRefine Shift Loss adapted to RNA structure refinement.

Components (all computed in FP32 with per-graph reduction):
  1. Modulus Loss: Asymmetric Huber (delta=0.5 A) + Quantile (tau=0.8) on ||v_pred|| - ||v_gt||.
  2. Gated Angle Loss: g(||v_gt||) * (1 - cos(v_pred, v_gt)), smoothly gated to 0 near ||v_gt|| = 0.
  3. Flexible Region Weighting W_i: uniform / Protenix pLDDT-based / stem-loop structural flexibility.
  4. Optional vector L2 baseline mode for clean Phase 3 ablations.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from abrefine_rna.models.ops.precision import grouped_mean


def compute_flexibility_weights(
    batch: torch.Tensor,
    mode: str = "uniform",
    atom_plddt: Optional[torch.Tensor] = None,
    has_confidence: Optional[torch.Tensor] = None,
    unpaired_mask: Optional[torch.Tensor] = None,
    w_min: float = 0.25,
    w_max: float = 2.5,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Compute per-atom flexible region weights W_i normalized to mean 1.0 per graph."""
    n = batch.shape[0]
    device = batch.device
    if mode == "uniform" or (mode == "plddt" and atom_plddt is None):
        return torch.ones(n, dtype=torch.float32, device=device)

    with torch.autocast(device_type=device.type, enabled=False):
        if mode == "plddt":
            plddt = atom_plddt.float().clamp(0.0, 1.0)
            w = w_min + (w_max - w_min) * ((1.0 - plddt) ** gamma)
            if has_confidence is not None:
                hc = has_confidence.float().reshape(-1)
                if hc.shape[0] != n:
                    hc = hc[batch]
                w = torch.where(hc > 0.5, w, torch.ones_like(w))
        elif mode == "stem_loop":
            if unpaired_mask is None:
                return torch.ones(n, dtype=torch.float32, device=device)
            u = unpaired_mask.float().clamp(0.0, 1.0)
            w = w_min + (w_max - w_min) * u
        elif mode == "hybrid":
            w_p = torch.ones(n, dtype=torch.float32, device=device)
            if atom_plddt is not None:
                plddt = atom_plddt.float().clamp(0.0, 1.0)
                w_p = w_min + (w_max - w_min) * ((1.0 - plddt) ** gamma)
                if has_confidence is not None:
                    hc = has_confidence.float().reshape(-1)
                    if hc.shape[0] != n:
                        hc = hc[batch]
                    w_p = torch.where(hc > 0.5, w_p, torch.ones_like(w_p))
            w_s = (
                (0.7 + 0.6 * unpaired_mask.float().clamp(0.0, 1.0))
                if unpaired_mask is not None
                else torch.ones_like(w_p)
            )
            w = w_p * w_s
        else:
            raise ValueError(f"Unknown flexibility weighting mode: {mode}")

        # Normalize per graph so mean weight per graph == 1.0
        g_mean = grouped_mean(w, batch, dim=0).clamp_min(1e-6)
        return w / g_mean[batch]


class ABRefineShiftLoss(nn.Module):
    """ABRefine Shift Loss, coupled Vector Huber (`huber_vec`), and Vector L2 (`l2`) losses."""

    def __init__(
        self,
        mode: str = "shift",
        huber_delta: float = 0.5,
        vec_huber_delta: float = 2.0,
        quantile_tau: float = 0.8,
        quantile_weight: float = 0.5,
        angle_weight: float = 1.0,
        l2_anchor_weight: float = 0.25,
        dir_gate_eps: float = 0.25,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in ("shift", "l2", "huber_vec"):
            raise ValueError(f"mode must be 'shift', 'l2', or 'huber_vec', got {mode}")
        self.mode = mode
        self.huber_delta = float(huber_delta)
        self.vec_huber_delta = float(vec_huber_delta)
        self.quantile_tau = float(quantile_tau)
        self.quantile_weight = float(quantile_weight)
        self.angle_weight = float(angle_weight)
        self.l2_anchor_weight = float(l2_anchor_weight)
        self.dir_gate_eps = float(dir_gate_eps)
        self.eps = float(eps)

    def forward(
        self,
        pred_disp: torch.Tensor,
        gt_disp: torch.Tensor,
        mask: torch.Tensor,
        batch: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute graph-averaged shift loss in FP32.

        Args:
            pred_disp: `[N, 3]` predicted coordinate displacement vectors.
            gt_disp: `[N, 3]` ground-truth displacement vectors (`pos_gt - pos_pred`).
            mask: `[N]` bool mask of observed target atoms.
            batch: `[N]` graph index per atom.
            weights: Optional `[N]` positive flexibility weights (mean ~ 1 per graph).
        """
        with torch.autocast(device_type=pred_disp.device.type, enabled=False):
            vp = pred_disp.float()
            vg = gt_disp.float()
            m = mask.to(dtype=torch.float32).reshape(-1)
            w = torch.ones_like(m) if weights is None else weights.float().reshape(-1)
            eff_w = m * w

            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

            def _graph_weighted_mean(per_atom: torch.Tensor) -> torch.Tensor:
                num = per_atom.new_zeros(num_graphs)
                den = per_atom.new_zeros(num_graphs)
                num.index_add_(0, batch, per_atom * eff_w)
                den.index_add_(0, batch, eff_w)
                valid_g = den > 1e-8
                if not valid_g.any():
                    return per_atom.sum() * 0.0
                return (num[valid_g] / den[valid_g]).mean()

            # Smooth Euclidean vector L2 error: sqrt(||vp - vg||^2 + eps^2) - eps
            diff_sq = ((vp - vg) ** 2).sum(dim=-1)
            vec_l2 = torch.sqrt(diff_sq + self.eps * self.eps) - self.eps
            loss_l2 = _graph_weighted_mean(vec_l2)

            if self.mode == "l2":
                return loss_l2, {
                    "shift_total": loss_l2.detach(),
                    "vec_l2": loss_l2.detach(),
                    "mod_loss": torch.zeros_like(loss_l2).detach(),
                    "angle_loss": torch.zeros_like(loss_l2).detach(),
                }

            if self.mode == "huber_vec":
                # Coupled 3D vector Huber / Smooth-L1: quadratic bowl for <delta (unbiased conditional
                # expectation E[v_gt | G], zero overshooting on <2 A & uncertain regions), linear above
                # delta to prevent >10 A misfold outliers from dominating gradients.
                vd = self.vec_huber_delta
                vec_huber = torch.where(vec_l2 <= vd, 0.5 * (vec_l2 * vec_l2) / vd, vec_l2 - 0.5 * vd)
                loss_vh = _graph_weighted_mean(vec_huber)
                return loss_vh, {
                    "shift_total": loss_vh.detach(),
                    "vec_l2": loss_l2.detach(),
                    "mod_loss": torch.zeros_like(loss_vh).detach(),
                    "angle_loss": torch.zeros_like(loss_vh).detach(),
                }

            # Smooth vector norms
            norm_p = torch.sqrt((vp * vp).sum(dim=-1) + self.eps * self.eps) - self.eps
            norm_g = torch.sqrt((vg * vg).sum(dim=-1) + self.eps * self.eps) - self.eps

            # Residual r = ||v_gt|| - ||v_pred|| (>0: under-predicted, <0: over-predicted)
            r = norm_g - norm_p
            abs_r = r.abs()
            d = self.huber_delta
            huber = torch.where(abs_r <= d, 0.5 * (r * r), d * (abs_r - 0.5 * d))

            # Asymmetric quantile weighting (tau=0.8) + pinball quantile term
            tau = self.quantile_tau
            asym_w = torch.where(r >= 0.0, torch.full_like(r, tau), torch.full_like(r, 1.0 - tau))
            asym_huber = 2.0 * asym_w * huber  # 2x keeps scale comparable to symmetric Huber
            pinball = torch.maximum(tau * r, (tau - 1.0) * r)
            per_atom_mod = asym_huber + self.quantile_weight * pinball
            loss_mod = _graph_weighted_mean(per_atom_mod)

            # Gated cosine direction loss: smooth gate prevents zero-vector angle noise
            dot = (vp * vg).sum(dim=-1)
            cos_sim = dot / (
                torch.sqrt((vp * vp).sum(dim=-1) + self.eps * self.eps)
                * torch.sqrt((vg * vg).sum(dim=-1) + self.eps * self.eps)
            )
            cos_sim = cos_sim.clamp(-1.0, 1.0)
            g_sq = (vg * vg).sum(dim=-1)
            dir_gate = g_sq / (g_sq + self.dir_gate_eps * self.dir_gate_eps)
            per_atom_angle = dir_gate * (1.0 - cos_sim)
            loss_angle = _graph_weighted_mean(per_atom_angle)

            total = loss_mod + self.angle_weight * loss_angle + self.l2_anchor_weight * loss_l2
            return total, {
                "shift_total": total.detach(),
                "mod_loss": loss_mod.detach(),
                "angle_loss": loss_angle.detach(),
                "vec_l2": loss_l2.detach(),
            }
