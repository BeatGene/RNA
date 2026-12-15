"""N1: Ground-Truth-Free Inference QA Scoring, Accept-or-Keep Gating & Shared-Backbone Residue QA Head.

Two complementary mechanisms:
  1. `GeometryQAGate`: Zero-ground-truth physical & stereochemical audit comparing input vs. refined
     structures (rigid-body residuals, bond/angle violation rates, steric clash rate, and displacement
     quantiles) to automatically reject stereo-collapsed outputs (`accept=False -> Keep Input`).
  2. `ResidueQAHead`: Lightweight residue-level neural QA head attached to shared backbone scalar features,
     predicting per-residue expected lDDT / refinement confidence for B-factor coloring in output mmCIFs.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from abrefine_rna.data.dataset import build_dynamic_edges_gpu
from abrefine_rna.geometry.kabsch import batched_kabsch_rmsd


@dataclass
class StructureGeometryStats:
    bond_viol_rate: float
    bond_err_p95_a: float
    angle_viol_rate: float
    angle_err_p95_deg: float
    clash_per_100_atoms: float
    base_rb_p95_a: float
    ribose_rb_p95_a: float
    phos_rb_p95_a: float
    rb_loss_total: float
    stereo_health_score: float  # in [0, 1], higher is cleaner

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class QAGateDecision:
    accept: bool
    qa_score: float  # in [0, 1], higher = safer / higher quality refined structure
    reasons: List[str]
    disp_mean_a: float
    disp_p95_a: float
    disp_max_a: float
    before: Dict[str, float]
    after: Dict[str, float]
    delta_bond_viol: float
    delta_angle_viol: float
    delta_clash_per_100: float
    delta_rb_loss: float

    def to_dict(self) -> Dict:
        return asdict(self)


class GeometryQAGate:
    """Zero-ground-truth geometric/physical audit & Accept-or-Keep safety gate."""

    def __init__(
        self,
        template_source: str = "ccd",
        bond_viol_cutoff_a: float = 0.08,
        angle_viol_cutoff_deg: float = 12.0,
        clash_cutoff_a: float = 2.20,
        max_delta_bond_viol: float = 0.03,
        max_delta_angle_viol: float = 0.04,
        max_delta_clash_per_100: float = 2.5,
        max_after_bond_viol: float = 0.08,
        max_after_phos_p95_a: float = 0.16,
        max_disp_p95_a: float = 6.0,
    ) -> None:
        from abrefine_rna.losses.rna_rb_loss import BACKBONE_ANGLE_IDEAL_DEG, RNARigidBodyLoss

        self.rb_loss_fn = RNARigidBodyLoss(template_source=template_source)
        self.bond_viol_cutoff_a = float(bond_viol_cutoff_a)
        self.angle_viol_cutoff_deg = float(angle_viol_cutoff_deg)
        self.clash_cutoff_a = float(clash_cutoff_a)
        self.max_delta_bond_viol = float(max_delta_bond_viol)
        self.max_delta_angle_viol = float(max_delta_angle_viol)
        self.max_delta_clash_per_100 = float(max_delta_clash_per_100)
        self.max_after_bond_viol = float(max_after_bond_viol)
        self.max_after_phos_p95_a = float(max_after_phos_p95_a)
        self.max_disp_p95_a = float(max_disp_p95_a)
        self.ideal_angles_deg = torch.tensor(BACKBONE_ANGLE_IDEAL_DEG, dtype=torch.float32)

    @torch.inference_mode()
    def audit_structure(self, pos: torch.Tensor, sample: Dict[str, torch.Tensor]) -> StructureGeometryStats:
        """Compute ground-truth-free stereochemical & rigid-body health metrics on a single RNA sample."""
        device = pos.device
        pos_f = pos.float()
        rb_fn = self.rb_loss_fn.to(device)
        b_idx = sample.get("batch", torch.zeros(pos_f.shape[0], dtype=torch.long, device=device)).to(device)
        static_e = sample["static_edge_index"].to(device)
        ei = build_dynamic_edges_gpu(pos_f, b_idx, max_radius=3.5, max_neighbors=32, static_edge_index=static_e)

        # 1. Covalent bonds
        bond_idx = sample["bond_index"].to(device)
        ideal_len = sample["ideal_bond_length"].to(device).float()
        if bond_idx.numel() > 0:
            d_bond = (pos_f[bond_idx[0]] - pos_f[bond_idx[1]]).norm(dim=-1)
            b_err = (d_bond - ideal_len).abs()
            bond_viol_rate = float((b_err > self.bond_viol_cutoff_a).float().mean().item())
            bond_err_p95 = float(torch.quantile(b_err, 0.95).item())
        else:
            bond_viol_rate, bond_err_p95 = 0.0, 0.0

        # 2. Backbone & glycosidic angles
        ang_trip = sample["angle_triplets"].to(device)
        ang_type = sample["angle_type_id"].to(device).long()
        if ang_trip.numel() > 0:
            v1 = pos_f[ang_trip[0]] - pos_f[ang_trip[1]]
            v2 = pos_f[ang_trip[2]] - pos_f[ang_trip[1]]
            cos_v = ((v1 * v2).sum(dim=-1) / (v1.norm(dim=-1) * v2.norm(dim=-1) + 1e-8)).clamp(-1.0, 1.0)
            deg_v = torch.rad2deg(torch.acos(cos_v))
            ideal_deg = self.ideal_angles_deg.to(device)[ang_type]
            a_err = (deg_v - ideal_deg).abs()
            angle_viol_rate = float((a_err > self.angle_viol_cutoff_deg).float().mean().item())
            angle_err_p95 = float(torch.quantile(a_err, 0.95).item())
        else:
            angle_viol_rate, angle_err_p95 = 0.0, 0.0

        # 3. Steric clashes (non-bonded atom pairs < clash_cutoff_a)
        clash_ex = sample["clash_exclusion_index"].to(device)
        clash_count = 0
        if ei.numel() > 0:
            u, v = ei[0], ei[1]
            upper = u < v
            u, v = u[upper], v[upper]
            dist = (pos_f[u] - pos_f[v]).norm(dim=-1)
            close = dist < self.clash_cutoff_a
            if close.any():
                uc, vc = u[close], v[close]
                if clash_ex.numel() > 0:
                    n_a = int(pos_f.shape[0]) + 1
                    ex_u = torch.minimum(clash_ex[0], clash_ex[1])
                    ex_v = torch.maximum(clash_ex[0], clash_ex[1])
                    ex_keys = ex_u.long() * n_a + ex_v.long()
                    cand_keys = uc.long() * n_a + vc.long()
                    keep = ~torch.isin(cand_keys, ex_keys)
                    clash_count = int(keep.sum().item())
                else:
                    clash_count = int(uc.numel())
        clash_per_100 = 100.0 * float(clash_count) / float(max(1, pos_f.shape[0]))

        # 4. Per-unit rigid-body Kabsch RMSD p95
        rtype_seq = sample["residue_type_seq"].to(device).long().clamp(0, 4)
        base_idx = sample["base_atom_idx"].to(device)
        rib_idx = sample["ribose_atom_idx"].to(device)
        phos_idx = sample["phos_atom_idx"].to(device)

        base_p95 = 0.0
        if base_idx.numel() > 0:
            coords, mask = rb_fn._gather_units(pos_f, base_idx)
            rmsd_b, val_b = batched_kabsch_rmsd(coords, rb_fn.base_templates[rtype_seq], mask=mask & rb_fn.base_template_valid[rtype_seq], min_atoms=4)
            if val_b.any():
                base_p95 = float(torch.quantile(rmsd_b[val_b], 0.95).item())

        rib_p95 = 0.0
        if rib_idx.numel() > 0:
            coords, mask = rb_fn._gather_units(pos_f, rib_idx)
            rc = coords.shape[0]
            r3, v3 = batched_kabsch_rmsd(coords, rb_fn.ribose_templates[0].unsqueeze(0).expand(rc, -1, -1), mask=mask, min_atoms=4)
            r2, v2 = batched_kabsch_rmsd(coords, rb_fn.ribose_templates[1].unsqueeze(0).expand(rc, -1, -1), mask=mask, min_atoms=4)
            vv = v3 & v2
            if vv.any():
                rib_p95 = float(torch.quantile(torch.minimum(r3, r2)[vv], 0.95).item())

        phos_p95 = 0.0
        if phos_idx.numel() > 0:
            coords, mask = rb_fn._gather_units(pos_f, phos_idx)
            rc = coords.shape[0]
            rp, vp = batched_kabsch_rmsd(coords, rb_fn.phos_template.unsqueeze(0).expand(rc, -1, -1), mask=mask, min_atoms=4)
            if vp.any():
                phos_p95 = float(torch.quantile(rp[vp], 0.95).item())

        rb_total, _ = rb_fn(
            pos_f,
            res_type_id=rtype_seq,
            base_atom_idx=base_idx,
            ribose_atom_idx=rib_idx,
            phos_atom_idx=phos_idx,
            r2_mode=False,
            bond_index=bond_idx,
            ideal_bond_length=ideal_len,
            angle_triplets=ang_trip,
            angle_type_id=ang_type,
            edge_index=ei,
            clash_exclusion_index=clash_ex,
        )

        # Monotone physical health score in (0, 1] — ~0.90-1.00 on clean RNA, drops sharply on stereo collapse
        penalty = (
            20.0 * bond_viol_rate
            + 12.0 * angle_viol_rate
            + 0.30 * max(0.0, clash_per_100 - 0.25)
            + 10.0 * max(0.0, base_p95 - 0.06)
            + 6.0 * max(0.0, phos_p95 - 0.15)
            + 0.15 * max(0.0, float(rb_total.item()) - 0.80)
        )
        health = float(math.exp(-penalty))
        return StructureGeometryStats(
            bond_viol_rate=round(bond_viol_rate, 5),
            bond_err_p95_a=round(bond_err_p95, 5),
            angle_viol_rate=round(angle_viol_rate, 5),
            angle_err_p95_deg=round(angle_err_p95, 3),
            clash_per_100_atoms=round(clash_per_100, 4),
            base_rb_p95_a=round(base_p95, 5),
            ribose_rb_p95_a=round(rib_p95, 5),
            phos_rb_p95_a=round(phos_p95, 5),
            rb_loss_total=round(float(rb_total.item()), 5),
            stereo_health_score=round(health, 5),
        )

    @torch.inference_mode()
    def evaluate_refinement(
        self,
        pos_before: torch.Tensor,
        pos_after: torch.Tensor,
        sample: Dict[str, torch.Tensor],
    ) -> QAGateDecision:
        """Decide whether to ACCEPT `pos_after` or KEEP `pos_before` without any ground truth."""
        s_before = self.audit_structure(pos_before, sample)
        s_after = self.audit_structure(pos_after, sample)

        disp = (pos_after.float() - pos_before.float()).norm(dim=-1)
        disp_mean = float(disp.mean().item())
        disp_p95 = float(torch.quantile(disp, 0.95).item())
        disp_max = float(disp.max().item())

        d_bond = s_after.bond_viol_rate - s_before.bond_viol_rate
        d_ang = s_after.angle_viol_rate - s_before.angle_viol_rate
        d_clash = s_after.clash_per_100_atoms - s_before.clash_per_100_atoms
        d_rb = s_after.rb_loss_total - s_before.rb_loss_total

        reasons: List[str] = []
        if d_bond > self.max_delta_bond_viol:
            reasons.append(f"bond_viol_increase ({d_bond:+.3f} > {self.max_delta_bond_viol})")
        if d_ang > self.max_delta_angle_viol:
            reasons.append(f"angle_viol_increase ({d_ang:+.3f} > {self.max_delta_angle_viol})")
        if d_clash > self.max_delta_clash_per_100:
            reasons.append(f"clash_increase ({d_clash:+.2f}/100 > {self.max_delta_clash_per_100})")
        if s_after.bond_viol_rate > self.max_after_bond_viol and d_bond > 0.005:
            reasons.append(f"high_after_bond_viol ({s_after.bond_viol_rate:.3f})")
        if s_after.phos_rb_p95_a > self.max_after_phos_p95_a and s_after.phos_rb_p95_a > s_before.phos_rb_p95_a + 0.02:
            reasons.append(f"phos_tetrahedron_distorted (p95={s_after.phos_rb_p95_a:.3f} A)")
        if disp_p95 > self.max_disp_p95_a:
            reasons.append(f"excessive_displacement (p95={disp_p95:.2f} A)")

        accept = len(reasons) == 0
        # Combine absolute stereo health and relative degradation into a single QA score in [0, 1]
        rel_pen = (
            15.0 * max(0.0, d_bond)
            + 10.0 * max(0.0, d_ang)
            + 0.30 * max(0.0, d_clash)
            + 0.40 * max(0.0, d_rb)
        )
        qa_score = float(s_after.stereo_health_score * math.exp(-rel_pen))
        return QAGateDecision(
            accept=accept,
            qa_score=round(qa_score, 5),
            reasons=reasons if reasons else ["OK: stereochemistry & geometry preserved"],
            disp_mean_a=round(disp_mean, 4),
            disp_p95_a=round(disp_p95, 4),
            disp_max_a=round(disp_max, 4),
            before=s_before.to_dict(),
            after=s_after.to_dict(),
            delta_bond_viol=round(d_bond, 5),
            delta_angle_viol=round(d_ang, 5),
            delta_clash_per_100=round(d_clash, 4),
            delta_rb_loss=round(d_rb, 5),
        )


def compute_residue_displacement_bfactors(
    pos_before: torch.Tensor,
    pos_after: torch.Tensor,
    residue_index: torch.Tensor,
    num_residues: int,
    scale_to_100: bool = False,
) -> np.ndarray:
    """Compute per-residue mean atomic displacement (A) for B-factor column visualization."""
    disp = (pos_after.float() - pos_before.float()).norm(dim=-1).cpu()
    ridx = residue_index.long().cpu()
    sums = torch.zeros(num_residues, dtype=torch.float32)
    cnts = torch.zeros(num_residues, dtype=torch.float32)
    sums.scatter_add_(0, ridx, disp)
    cnts.scatter_add_(0, ridx, torch.ones_like(disp))
    per_res = (sums / cnts.clamp_min(1.0)).numpy()
    if scale_to_100:
        # Map 0..2.0 A displacement smoothly to 100..0 confidence-like score if requested
        return np.clip(100.0 * np.exp(-per_res), 0.0, 100.0)
    return per_res


class ResidueQAHead(nn.Module):
    """Lightweight shared-backbone residue-level QA prediction head (expected lDDT & confidence)."""

    def __init__(self, in_channels: int = 72, hidden_channels: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 2),  # [pred_lddt_logit, pred_disp_log]
        )

    def forward(
        self,
        atom_scalar_feat: torch.Tensor,
        residue_index: torch.Tensor,
        num_residues: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool atomic scalar features to residues and predict `(pred_lddt [R], pred_disp_a [R])`."""
        s = atom_scalar_feat.float()
        ridx = residue_index.long()
        R = int(num_residues) if num_residues is not None else int(ridx.max().item()) + 1
        sums = torch.zeros(R, s.shape[-1], device=s.device, dtype=torch.float32)
        cnts = torch.zeros(R, device=s.device, dtype=torch.float32)
        sums.scatter_add_(0, ridx.unsqueeze(-1).expand(-1, s.shape[-1]), s)
        cnts.scatter_add_(0, ridx, torch.ones_like(ridx, dtype=torch.float32))
        res_feat = sums / cnts.clamp_min(1.0).unsqueeze(-1)
        out = self.net(res_feat)
        pred_lddt = torch.sigmoid(out[:, 0])
        pred_disp_a = torch.nn.functional.softplus(out[:, 1])
        return pred_lddt, pred_disp_a
