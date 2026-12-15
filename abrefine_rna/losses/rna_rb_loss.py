"""Fully vectorized FP32 RNA Rigid-Body Loss (RNA-RB Loss) + Bond/Angle/Clash Geometry Loss.

Zero Python per-residue loops: uses pre-indexed `[N_res, K]` atom gather indices built once
during sample preparation and executes single batched `torch.linalg.svd` Kabsch calls in FP32.

Supports BOTH representations:
  - Paradigm R1 (all-atom): Base+C1' rigid template + dual-pucker Ribose (C3'-endo / C2'-endo)
    + Phosphate tetrahedron + all covalent bond lengths + backbone angles + non-bonded clash.
  - Paradigm R2 (backbone-centric): Dual-pucker R2-Ribose (C5',C4',C3',O3',C1') + backbone
    covalent bonds (including cross-res O3'-P and glycosidic C1'-N9/N1) + backbone angles + clash.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from abrefine_rna.constants import (
    IDEAL_C3_O3_P_ANGLE_DEG,
    IDEAL_O3_P_O5_ANGLE_DEG,
    IDEAL_P_O5_C5_ANGLE_DEG,
)
from abrefine_rna.geometry.kabsch import batched_kabsch_rmsd


TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
CCD_TEMPLATE_PATH = TEMPLATES_DIR / "rna_ccd_templates.json"
EMPIRICAL_TEMPLATE_PATH = TEMPLATES_DIR / "rna_ideal_templates.json"
DEFAULT_TEMPLATE_PATH = CCD_TEMPLATE_PATH if CCD_TEMPLATE_PATH.is_file() else EMPIRICAL_TEMPLATE_PATH


def resolve_template_path(
    template_source: str = "ccd",
    template_path: Optional[Path] = None,
) -> Path:
    """Resolve rigid-body template JSON path by standard name ('ccd' or 'empirical') or explicit path."""
    if template_path is not None:
        return Path(template_path)
    src = str(template_source).strip().lower()
    if src == "ccd":
        if CCD_TEMPLATE_PATH.is_file():
            return CCD_TEMPLATE_PATH
        raise FileNotFoundError(f"Standard CCD template not found: {CCD_TEMPLATE_PATH}")
    if src == "empirical":
        return EMPIRICAL_TEMPLATE_PATH
    raise ValueError(f"Unknown template_source={template_source!r}; expected 'ccd' or 'empirical'")

# Ideal cosine values for key RNA backbone & glycosidic bond angles
BACKBONE_ANGLE_IDEAL_DEG = (
    IDEAL_C3_O3_P_ANGLE_DEG,  # 0: C3'(i) - O3'(i) - P(i+1)   ~ 120.1 deg
    IDEAL_O3_P_O5_ANGLE_DEG,  # 1: O3'(i) - P(i+1) - O5'(i+1) ~ 104.0 deg
    IDEAL_P_O5_C5_ANGLE_DEG,  # 2: P(i)   - O5'(i) - C5'(i)   ~ 120.9 deg
    111.5,                    # 3: O5'(i) - C5'(i) - C4'(i)   ~ 111.5 deg
    115.8,                    # 4: C5'(i) - C4'(i) - C3'(i)   ~ 115.8 deg
    112.5,                    # 5: C4'(i) - C3'(i) - O3'(i)   ~ 112.5 deg
    124.1,                    # 6: (deprecated non-bonded C4'-C1'-N, kept only for index compat)
    108.2,                    # 7: O3'(i-1)-P(i)   - OP1(i)   ~ 108.2 deg
    108.2,                    # 8: O3'(i-1)-P(i)   - OP2(i)   ~ 108.2 deg
    108.8,                    # 9: O4'(i) - C1'(i) - N9/N1(i) ~ 108.8 deg
    112.5,                    # 10: C2'(i)- C1'(i) - N9/N1(i) ~ 112.5 deg
)


def load_ideal_templates(path: Path = DEFAULT_TEMPLATE_PATH) -> Dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class RNARigidBodyLoss(nn.Module):
    """Differentiable FP32 RNA physical constraint loss (RB templates + bonds + angles + clash)."""

    def __init__(
        self,
        template_path: Optional[Path] = None,
        template_source: str = "ccd",
        w_base_rb: float = 1.0,
        w_ribose_rb: float = 1.0,
        w_phos_rb: float = 1.0,
        w_bond: float = 4.0,
        w_angle: float = 4.0,
        w_clash: float = 4.0,
        bond_tol_a: float = 0.025,
        angle_tol_cos: float = 0.05,
        rb_tol_a: float = 0.05,
        clash_cutoff_a: float = 2.40,
        clash_search_radius_a: float = 3.20,
        smooth_guardrail: bool = True,
    ) -> None:
        super().__init__()
        self.template_source = str(template_source).strip().lower()
        resolved_path = resolve_template_path(template_source=self.template_source, template_path=template_path)
        self.template_path = resolved_path
        self.w_base_rb = float(w_base_rb)
        self.w_ribose_rb = float(w_ribose_rb)
        self.w_phos_rb = float(w_phos_rb)
        self.w_bond = float(w_bond)
        self.w_angle = float(w_angle)
        self.w_clash = float(w_clash)
        self.bond_tol_a = float(bond_tol_a)
        self.angle_tol_cos = float(angle_tol_cos)
        self.rb_tol_a = float(rb_tol_a)
        self.clash_cutoff_a = float(clash_cutoff_a)
        self.clash_search_radius_a = float(clash_search_radius_a)
        self.smooth_guardrail = bool(smooth_guardrail)

        raw = load_ideal_templates(resolved_path)

        # Register padded base templates [5, 12, 3] (res_type 0=A, 1=C, 2=G, 3=U, 4=UNK)
        max_base_k = 12
        base_coords = torch.zeros(5, max_base_k, 3, dtype=torch.float32)
        base_valid = torch.zeros(5, max_base_k, dtype=torch.bool)
        for rid, code in enumerate(("A", "C", "G", "U")):
            c = torch.tensor(raw["bases"][code]["coords"], dtype=torch.float32)
            base_coords[rid, : c.shape[0]] = c
            base_valid[rid, : c.shape[0]] = True
        self.register_buffer("base_templates", base_coords)
        self.register_buffer("base_template_valid", base_valid)

        # Dual-pucker R1 ribose templates [2, 8, 3]
        rib_c3 = torch.tensor(raw["ribose"]["c3_endo"]["coords"], dtype=torch.float32)
        rib_c2 = torch.tensor(raw["ribose"]["c2_endo"]["coords"], dtype=torch.float32)
        self.register_buffer("ribose_templates", torch.stack([rib_c3, rib_c2], dim=0))

        # Dual-pucker R2 ribose+anchor templates [2, 6, 3] (C5',C4',C3',O3',C1',N9/N1)
        r2_c3 = torch.tensor(raw["r2_ribose"]["c3_endo"]["coords"], dtype=torch.float32)
        r2_c2 = torch.tensor(raw["r2_ribose"]["c2_endo"]["coords"], dtype=torch.float32)
        self.register_buffer("r2_ribose_templates", torch.stack([r2_c3, r2_c2], dim=0))

        # 5-atom cross-residue Phosphate tetrahedron template [5, 3] (O3'_prev, P, OP1, OP2, O5')
        phos5 = torch.tensor(raw["phosphate_cross"]["coords"], dtype=torch.float32)
        self.register_buffer("phos_template", phos5)

        # Ideal angle cosines [7]
        ideal_cos = torch.tensor(
            [math.cos(math.radians(deg)) for deg in BACKBONE_ANGLE_IDEAL_DEG],
            dtype=torch.float32,
        )
        self.register_buffer("ideal_angle_cos", ideal_cos)

    @staticmethod
    def _gather_units(
        pos: torch.Tensor,
        idx_table: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather `[R, K, 3]` coordinates from `[N, 3]` where `idx_table` has `-1` for missing atoms."""
        mask = idx_table >= 0
        safe_idx = idx_table.clamp_min(0)
        coords = pos[safe_idx]  # [R, K, 3]
        return coords, mask

    def _bond_loss(
        self,
        pos: torch.Tensor,
        bond_index: Optional[torch.Tensor],
        ideal_bond_length: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if bond_index is None or ideal_bond_length is None or bond_index.numel() == 0:
            return pos.new_zeros(())
        src, dst = bond_index[0], bond_index[1]
        diff = pos[src] - pos[dst]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
        err = (dist - ideal_bond_length.float()).abs()
        excess = torch.relu(err - self.bond_tol_a)
        if self.smooth_guardrail:
            # C1-smooth flat-bottom quadratic guardrail: zero gradient inside native tolerance,
            # strong restoring force once exceeding bond_tol_a (well before OST ~0.10 A cutoff).
            per_bond = 4.0 * excess * excess
        else:
            per_bond = 2.0 * excess * excess + excess
        # Combine mean + top-5% worst bonds so isolated O3'-P / O5'-C5' distortions are never diluted!
        k_top = max(1, int(per_bond.numel() * 0.05))
        top_vals = torch.topk(per_bond, k_top, largest=True).values
        return per_bond.mean() + 0.5 * top_vals.mean()

    def _angle_loss(
        self,
        pos: torch.Tensor,
        angle_triplets: Optional[torch.Tensor],
        angle_type_id: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if angle_triplets is None or angle_type_id is None or angle_triplets.numel() == 0:
            return pos.new_zeros(())
        a1, a2, a3 = angle_triplets[0], angle_triplets[1], angle_triplets[2]
        v1 = pos[a1] - pos[a2]
        v2 = pos[a3] - pos[a2]
        n1 = torch.sqrt((v1 * v1).sum(dim=-1) + 1e-8)
        n2 = torch.sqrt((v2 * v2).sum(dim=-1) + 1e-8)
        cos_cur = ((v1 * v2).sum(dim=-1) / (n1 * n2)).clamp(-1.0, 1.0)
        cos_target = self.ideal_angle_cos[angle_type_id.long()]
        excess = torch.relu((cos_cur - cos_target).abs() - self.angle_tol_cos)
        if self.smooth_guardrail:
            per_ang = 4.0 * excess * excess
        else:
            per_ang = 2.0 * excess * excess + 0.5 * excess
        k_top = max(1, int(per_ang.numel() * 0.05))
        top_vals = torch.topk(per_ang, k_top, largest=True).values
        return per_ang.mean() + 0.5 * top_vals.mean()

    def _clash_loss(
        self,
        pos: torch.Tensor,
        edge_index: Optional[torch.Tensor],
        clash_exclusion_index: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Vectorized steric clash penalty on candidate neighbor edges excluding 1-2/1-3 bonded pairs."""
        if edge_index is None or edge_index.numel() == 0:
            return pos.new_zeros(())
        src, dst = edge_index[0], edge_index[1]
        upper = src < dst
        if not upper.any():
            return pos.new_zeros(())
        src, dst = src[upper], dst[upper]

        diff = pos[src] - pos[dst]
        dist_sq = (diff * diff).sum(dim=-1)
        close = dist_sq < (self.clash_cutoff_a * self.clash_cutoff_a)
        if not close.any():
            return pos.new_zeros(())
        src, dst, dist_sq = src[close], dst[close], dist_sq[close]

        if clash_exclusion_index is not None and clash_exclusion_index.numel() > 0:
            n_atoms = int(pos.shape[0]) + 1
            ex_u = torch.minimum(clash_exclusion_index[0], clash_exclusion_index[1])
            ex_v = torch.maximum(clash_exclusion_index[0], clash_exclusion_index[1])
            ex_keys = ex_u.long() * n_atoms + ex_v.long()
            cand_keys = src.long() * n_atoms + dst.long()
            is_excluded = torch.isin(cand_keys, ex_keys)
            keep = ~is_excluded
            if not keep.any():
                return pos.new_zeros(())
            dist_sq = dist_sq[keep]

        dist = torch.sqrt(dist_sq + 1e-8)
        overlap = torch.relu(self.clash_cutoff_a - dist)
        if self.smooth_guardrail:
            per_pair = 2.0 * overlap * overlap
        else:
            per_pair = overlap * overlap + 0.5 * overlap
        # Scale by atom count with 5x amplification so steric clashes receive crisp repulsive forces
        return 5.0 * per_pair.sum() / float(max(1, pos.shape[0]))

    def forward(
        self,
        pos_refined: torch.Tensor,
        res_type_id: Optional[torch.Tensor] = None,
        base_atom_idx: Optional[torch.Tensor] = None,
        ribose_atom_idx: Optional[torch.Tensor] = None,
        phos_atom_idx: Optional[torch.Tensor] = None,
        r2_mode: bool = False,
        bond_index: Optional[torch.Tensor] = None,
        ideal_bond_length: Optional[torch.Tensor] = None,
        angle_triplets: Optional[torch.Tensor] = None,
        angle_type_id: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        clash_exclusion_index: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute full RNA-RB physical constraint loss in FP32."""
        with torch.autocast(device_type=pos_refined.device.type, enabled=False):
            pos = pos_refined.float()
            zero = pos.new_zeros(())

            # 1. Base + C1' rigid-body Kabsch RMSD (R1 only)
            loss_base = zero
            if (not r2_mode) and self.w_base_rb > 0 and base_atom_idx is not None and res_type_id is not None and base_atom_idx.numel() > 0:
                coords, mask = self._gather_units(pos, base_atom_idx)
                rtype = res_type_id.long().clamp(0, 4)
                tmpl = self.base_templates[rtype]
                tmpl_mask = mask & self.base_template_valid[rtype]
                rmsd, valid = batched_kabsch_rmsd(coords, tmpl, mask=tmpl_mask, min_atoms=4)
                if valid.any():
                    if self.smooth_guardrail:
                        ex = torch.relu(rmsd[valid] - self.rb_tol_a)
                        loss_base = (4.0 * ex * ex).mean()
                    else:
                        loss_base = rmsd[valid].mean()

            # 2. Dual-pucker Ribose rigid-body Kabsch RMSD (C3'-endo vs C2'-endo -> min per residue!)
            loss_ribose = zero
            if self.w_ribose_rb > 0 and ribose_atom_idx is not None and ribose_atom_idx.numel() > 0:
                coords, mask = self._gather_units(pos, ribose_atom_idx)
                r_count = coords.shape[0]
                templates = self.r2_ribose_templates if r2_mode else self.ribose_templates
                t_c3 = templates[0].unsqueeze(0).expand(r_count, -1, -1)
                t_c2 = templates[1].unsqueeze(0).expand(r_count, -1, -1)
                rmsd_c3, valid_c3 = batched_kabsch_rmsd(coords, t_c3, mask=mask, min_atoms=4)
                rmsd_c2, valid_c2 = batched_kabsch_rmsd(coords, t_c2, mask=mask, min_atoms=4)
                valid = valid_c3 & valid_c2
                if valid.any():
                    best_pucker_rmsd = torch.minimum(rmsd_c3, rmsd_c2)
                    if self.smooth_guardrail:
                        ex = torch.relu(best_pucker_rmsd[valid] - self.rb_tol_a)
                        loss_ribose = (4.0 * ex * ex).mean()
                    else:
                        loss_ribose = best_pucker_rmsd[valid].mean()

            # 3. Phosphate tetrahedron rigid-body Kabsch RMSD (R1 only)
            loss_phos = zero
            if (not r2_mode) and self.w_phos_rb > 0 and phos_atom_idx is not None and phos_atom_idx.numel() > 0:
                coords, mask = self._gather_units(pos, phos_atom_idx)
                r_count = coords.shape[0]
                t_phos = self.phos_template.unsqueeze(0).expand(r_count, -1, -1)
                rmsd_p, valid_p = batched_kabsch_rmsd(coords, t_phos, mask=mask, min_atoms=4)
                if valid_p.any():
                    if self.smooth_guardrail:
                        ex = torch.relu(rmsd_p[valid_p] - self.rb_tol_a)
                        loss_phos = (4.0 * ex * ex).mean()
                    else:
                        loss_phos = rmsd_p[valid_p].mean()

            # 4. Covalent bond lengths (including cross-residue O3'-P)
            loss_bond = self._bond_loss(pos, bond_index, ideal_bond_length) if self.w_bond > 0 else zero

            # 5. Backbone angles (including cross-residue C3'-O3'-P, O3'-P-O5')
            loss_angle = self._angle_loss(pos, angle_triplets, angle_type_id) if self.w_angle > 0 else zero

            # 6. Steric clash penalty
            loss_clash = self._clash_loss(pos, edge_index, clash_exclusion_index) if self.w_clash > 0 else zero

            total = (
                self.w_base_rb * loss_base
                + self.w_ribose_rb * loss_ribose
                + self.w_phos_rb * loss_phos
                + self.w_bond * loss_bond
                + self.w_angle * loss_angle
                + self.w_clash * loss_clash
            )
            return total, {
                "rb_total": total.detach(),
                "rb_base": loss_base.detach(),
                "rb_ribose": loss_ribose.detach(),
                "rb_phos": loss_phos.detach(),
                "rb_bond": loss_bond.detach(),
                "rb_angle": loss_angle.detach(),
                "rb_clash": loss_clash.detach(),
            }
