"""N6: Differentiable RNA Base-Pairing (WC / NWC) & Pi-Pi Base-Stacking Geometric Prior Loss.

Automatically extracts canonical/non-canonical base-pairing hydrogen-bond pairs, base-plane coplanarity pairs,
and pi-pi base-stacking geometry targets from native RNA structures, and enforces them during refinement using
C1-smooth flat-bottom quadratic deadzone penalties in FP32.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from abrefine_rna.constants import ATOM_NAME_TO_ID

# Hydrogen-bond donor/acceptor heavy atoms on RNA nucleobases (Watson-Crick, Hoogsteen, Sugar edge)
BASE_HBOND_ATOM_IDS = {
    0: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "N6", "N7", "N3", "C2", "C8")),           # A
    1: tuple(ATOM_NAME_TO_ID[a] for a in ("N3", "O2", "N4")),                             # C
    2: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "O6", "N2", "N7", "N3")),                 # G
    3: tuple(ATOM_NAME_TO_ID[a] for a in ("N3", "O2", "O4")),                             # U
}
# Strict polar H-bond atoms (N/O only) for canonical/non-canonical H-bond detection
POLAR_BASE_ATOM_IDS = {
    0: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "N6", "N7", "N3")),
    1: tuple(ATOM_NAME_TO_ID[a] for a in ("N3", "O2", "N4")),
    2: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "O6", "N2", "N7", "N3")),
    3: tuple(ATOM_NAME_TO_ID[a] for a in ("N3", "O2", "O4")),
}

# 6-membered ring atoms defining base ring plane and centroid for each nucleotide type
RING_ATOMS_BY_RES = {
    0: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "C2", "N3", "C4", "C5", "C6")),
    1: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "C2", "N3", "C4", "C5", "C6")),
    2: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "C2", "N3", "C4", "C5", "C6")),
    3: tuple(ATOM_NAME_TO_ID[a] for a in ("N1", "C2", "N3", "C4", "C5", "C6")),
}

ID_C2 = ATOM_NAME_TO_ID["C2"]
ID_C4 = ATOM_NAME_TO_ID["C4"]
ID_C6 = ATOM_NAME_TO_ID["C6"]


def _base_ring_geometry(
    pos: torch.Tensor,
    ring_atom_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-residue 6-membered ring centroids [R, 3], unit normals [R, 3], and valid mask [R].

    `ring_atom_idx`: [R, 6] containing atom indices for (N1, C2, N3, C4, C5, C6) or -1 if missing.
    """
    valid = (ring_atom_idx >= 0).all(dim=-1)
    safe = ring_atom_idx.clamp_min(0)
    pts = pos[safe]  # [R, 6, 3]
    centers = pts.mean(dim=1)  # [R, 3]
    # Normal via C2-N1 x C6-N1 + C4-C2 x C6-C2 for symmetry & numerical stability
    v1 = pts[:, 3] - pts[:, 1]  # C4 - C2
    v2 = pts[:, 5] - pts[:, 1]  # C6 - C2
    normals = F.normalize(torch.cross(v1, v2, dim=-1), dim=-1, eps=1e-6)
    normals = torch.where(valid.unsqueeze(-1), normals, torch.zeros_like(normals))
    return centers, normals, valid


def extract_native_base_interactions(
    pos_gt: torch.Tensor,
    atom_name_id: torch.Tensor,
    residue_index: torch.Tensor,
    residue_type_seq: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
    res_batch: Optional[torch.Tensor] = None,
    hbond_min_a: float = 2.40,
    hbond_max_a: float = 3.55,
    pair_coplanarity_min: float = 0.70,
    stack_dist_min_a: float = 2.80,
    stack_dist_max_a: float = 4.65,
    stack_cos_min: float = 0.72,
    stack_lateral_max_a: float = 3.20,
) -> Dict[str, torch.Tensor]:
    """Extract base-pairing H-bonds, coplanar pair indices, and pi-pi stacking pairs from native coords.

    Fully vectorized per batch item (no O(N^2) Python inner loops).
    """
    device = pos_gt.device
    pos = pos_gt.detach().float()
    num_res = residue_type_seq.shape[0]
    if res_batch is None:
        res_batch = torch.zeros(num_res, dtype=torch.long, device=device)

    # Build [R, 29] lookup table for valid native atoms
    lookup = torch.full((num_res, 29), -1, dtype=torch.long, device=device)
    aid = atom_name_id.long().clamp(0, 28)
    ridx = residue_index.long()
    atom_ids = torch.arange(pos.shape[0], dtype=torch.long, device=device)
    if target_mask is not None:
        keep = target_mask.bool()
        lookup[ridx[keep], aid[keep]] = atom_ids[keep]
    else:
        lookup[ridx, aid] = atom_ids

    ring_ids = torch.tensor(RING_ATOMS_BY_RES[0], dtype=torch.long, device=device)
    ring_atom_idx = lookup[:, ring_ids]  # [R, 6]
    centers, normals, ring_valid = _base_ring_geometry(pos, ring_atom_idx)

    hb_u_list, hb_v_list, hb_d_list = [], [], []
    bp_i_list, bp_j_list, bp_cos_list = [], [], []
    st_i_list, st_j_list, st_d_list, st_cos_list = [], [], [], []

    for b_id in torch.unique(res_batch):
        idx = (res_batch == b_id).nonzero(as_tuple=False).squeeze(-1)
        L = idx.shape[0]
        if L < 2:
            continue
        c_b = centers[idx]
        n_b = normals[idx]
        v_b = ring_valid[idx]
        both_v = v_b.unsqueeze(1) & v_b.unsqueeze(0)

        d_cent = torch.cdist(c_b, c_b)  # [L, L]
        abs_cos = (n_b @ n_b.T).abs().clamp(0.0, 1.0)
        ar = torch.arange(L, device=device)
        upper = ar.unsqueeze(1) < ar.unsqueeze(0)
        seq_gap = (ar.unsqueeze(0) - ar.unsqueeze(1)).abs()

        # --- 1. Pi-Pi Base Stacking Detection ---
        # Vector between ring centroids decomposed along mean normal (vertical rise vs lateral slide)
        rel = c_b.unsqueeze(0) - c_b.unsqueeze(1)  # [L, L, 3]
        dot_n = (rel * n_b.unsqueeze(1)).sum(dim=-1).abs()  # vertical projection onto ring i normal
        lat_sq = (d_cent * d_cent - dot_n * dot_n).clamp_min(0.0)
        lat = torch.sqrt(lat_sq + 1e-8)

        stack_mask = (
            upper
            & both_v
            & (d_cent >= stack_dist_min_a)
            & (d_cent <= stack_dist_max_a)
            & (abs_cos >= stack_cos_min)
            & (dot_n >= 2.50)
            & (lat <= stack_lateral_max_a)
        )
        si, sj = stack_mask.nonzero(as_tuple=True)
        if si.numel() > 0:
            st_i_list.append(idx[si])
            st_j_list.append(idx[sj])
            st_d_list.append(d_cent[si, sj])
            st_cos_list.append(abs_cos[si, sj])

        # --- 2. Base-Pairing Detection (WC & NWC, |i-j| >= 3) ---
        cand_pair_mask = (
            upper
            & both_v
            & (seq_gap >= 3)
            & (d_cent >= 4.2)
            & (d_cent <= 12.2)
            & (abs_cos >= pair_coplanarity_min)
            & (dot_n <= 2.6)  # rings lie roughly in the same plane (not stacked)
        )
        ci, cj = cand_pair_mask.nonzero(as_tuple=True)
        if ci.numel() > 0:
            for pi_loc, pj_loc in zip(ci.tolist(), cj.tolist()):
                gi = int(idx[pi_loc].item())
                gj = int(idx[pj_loc].item())
                rti = int(residue_type_seq[gi].item())
                rtj = int(residue_type_seq[gj].item())
                if rti not in POLAR_BASE_ATOM_IDS or rtj not in POLAR_BASE_ATOM_IDS:
                    continue
                ai = [int(lookup[gi, a].item()) for a in POLAR_BASE_ATOM_IDS[rti] if lookup[gi, a].item() >= 0]
                aj = [int(lookup[gj, a].item()) for a in POLAR_BASE_ATOM_IDS[rtj] if lookup[gj, a].item() >= 0]
                if not ai or not aj:
                    continue
                ti = torch.tensor(ai, dtype=torch.long, device=device)
                tj = torch.tensor(aj, dtype=torch.long, device=device)
                d_hb = torch.cdist(pos[ti], pos[tj])
                hb_ok = (d_hb >= hbond_min_a) & (d_hb <= hbond_max_a)
                if int(hb_ok.sum().item()) >= 2:
                    # Confirmed base pair (>= 2 polar H-bonds + coplanar rings)
                    hu, hv = hb_ok.nonzero(as_tuple=True)
                    hb_u_list.append(ti[hu])
                    hb_v_list.append(tj[hv])
                    hb_d_list.append(d_hb[hu, hv])
                    bp_i_list.append(torch.tensor([gi], dtype=torch.long, device=device))
                    bp_j_list.append(torch.tensor([gj], dtype=torch.long, device=device))
                    bp_cos_list.append(abs_cos[pi_loc, pj_loc].unsqueeze(0))

    def _cat(lst, dtype, empty_shape=(0,)):
        return torch.cat(lst, dim=0) if lst else torch.empty(empty_shape, dtype=dtype, device=device)

    hb_u = _cat(hb_u_list, torch.long)
    hb_v = _cat(hb_v_list, torch.long)
    return {
        "ring_atom_idx": ring_atom_idx,
        "hbond_pairs": torch.stack([hb_u, hb_v], dim=0) if hb_u.numel() > 0 else torch.empty((2, 0), dtype=torch.long, device=device),
        "hbond_targets": _cat(hb_d_list, torch.float32),
        "pair_res_i": _cat(bp_i_list, torch.long),
        "pair_res_j": _cat(bp_j_list, torch.long),
        "pair_cos_targets": _cat(bp_cos_list, torch.float32),
        "stack_res_i": _cat(st_i_list, torch.long),
        "stack_res_j": _cat(st_j_list, torch.long),
        "stack_dist_targets": _cat(st_d_list, torch.float32),
        "stack_cos_targets": _cat(st_cos_list, torch.float32),
    }


class RNABaseInteractionLoss(nn.Module):
    """Differentiable C1 flat-bottom loss enforcing RNA base-pairing H-bonds, coplanarity & pi-pi stacking."""

    def __init__(
        self,
        w_hbond: float = 2.0,
        w_coplanar: float = 1.0,
        w_stack_dist: float = 1.5,
        w_stack_angle: float = 1.0,
        hbond_tol_a: float = 0.12,
        coplanar_tol: float = 0.04,
        stack_dist_tol_a: float = 0.15,
        stack_angle_tol: float = 0.05,
    ) -> None:
        super().__init__()
        self.w_hbond = float(w_hbond)
        self.w_coplanar = float(w_coplanar)
        self.w_stack_dist = float(w_stack_dist)
        self.w_stack_angle = float(w_stack_angle)
        self.hbond_tol_a = float(hbond_tol_a)
        self.coplanar_tol = float(coplanar_tol)
        self.stack_dist_tol_a = float(stack_dist_tol_a)
        self.stack_angle_tol = float(stack_angle_tol)

    def forward(
        self,
        pos_refined: torch.Tensor,
        pos_gt: torch.Tensor,
        atom_name_id: torch.Tensor,
        residue_index: torch.Tensor,
        residue_type_seq: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,
        res_batch: Optional[torch.Tensor] = None,
        precomputed: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.autocast(device_type=pos_refined.device.type, enabled=False):
            pos = pos_refined.float()
            zero = pos.new_zeros(())
            inter = precomputed if precomputed is not None else extract_native_base_interactions(
                pos_gt, atom_name_id, residue_index, residue_type_seq, target_mask=target_mask, res_batch=res_batch
            )

            centers, normals, _ = _base_ring_geometry(pos, inter["ring_atom_idx"])

            # 1. Base-pair hydrogen bond length preservation (C1 flat-bottom quadratic)
            loss_hb = zero
            hb_pairs = inter["hbond_pairs"]
            if hb_pairs.numel() > 0:
                diff = pos[hb_pairs[0]] - pos[hb_pairs[1]]
                dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-8)
                err = (dist - inter["hbond_targets"]).abs()
                ex = F.relu(err - self.hbond_tol_a)
                loss_hb = (2.0 * ex * ex).mean()

            # 2. Base-pair ring coplanarity preservation
            loss_cop = zero
            if inter["pair_res_i"].numel() > 0:
                ni = normals[inter["pair_res_i"]]
                nj = normals[inter["pair_res_j"]]
                cos_cur = (ni * nj).sum(dim=-1).abs().clamp(0.0, 1.0)
                ex = F.relu((inter["pair_cos_targets"] - cos_cur) - self.coplanar_tol)
                loss_cop = (4.0 * ex * ex).mean()

            # 3. Pi-Pi stacking ring-centroid distance & plane parallelism
            loss_sd = zero
            loss_sa = zero
            if inter["stack_res_i"].numel() > 0:
                si, sj = inter["stack_res_i"], inter["stack_res_j"]
                s_diff = centers[si] - centers[sj]
                s_dist = torch.sqrt((s_diff * s_diff).sum(dim=-1) + 1e-8)
                ex_d = F.relu((s_dist - inter["stack_dist_targets"]).abs() - self.stack_dist_tol_a)
                loss_sd = (2.0 * ex_d * ex_d).mean()

                s_cos = (normals[si] * normals[sj]).sum(dim=-1).abs().clamp(0.0, 1.0)
                ex_a = F.relu((inter["stack_cos_targets"] - s_cos) - self.stack_angle_tol)
                loss_sa = (4.0 * ex_a * ex_a).mean()

            total = (
                self.w_hbond * loss_hb
                + self.w_coplanar * loss_cop
                + self.w_stack_dist * loss_sd
                + self.w_stack_angle * loss_sa
            )
            return total, {
                "base_inter_total": total.detach(),
                "base_hbond": loss_hb.detach(),
                "base_coplanar": loss_cop.detach(),
                "base_stack_dist": loss_sd.detach(),
                "base_stack_angle": loss_sa.detach(),
                "n_hbonds": torch.tensor(hb_pairs.shape[1], device=pos.device),
                "n_pairs": torch.tensor(inter["pair_res_i"].numel(), device=pos.device),
                "n_stacks": torch.tensor(inter["stack_res_i"].numel(), device=pos.device),
            }
