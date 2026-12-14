"""Differentiable rigid-frame full-atom reconstruction for Paradigm R2 (Backbone-Centric RNA).

Reconstructs all heavy atoms `[N_all, 3]` from refined R2 backbone coordinates
(`P, O5', C5', C4', C3', O3', C1', N9/N1`) by rigidly transporting:
  1. Base heavy atoms via `(origin=N9/N1, x=C1', xy=C4')` -> 0.000 A internal base distortion.
  2. Non-R2 ribose atoms (`C2', O2', O4'`) via 3-point Kabsch frame on `(C4', C3', C1')`.
  3. Phosphate oxygens (`OP1, OP2, OP3`) via cross-residue tetrahedral frame
     `(origin=P(i), x=O5'(i), xy=O3'(i-1))` (falls back to `(P, O5', C5')` at 5'-end) -> eliminates
     O3'(i-1)-P(i)-OP1/OP2 angle & clash violations!

100% out-of-place differentiable in FP32 so R2 training can backprop full-atom clash & base accuracy.
"""

from __future__ import annotations

import torch

from abrefine_rna.constants import ATOM_NAME_TO_ID
from abrefine_rna.geometry.kabsch import batched_kabsch_align, build_local_frame

ID_P = ATOM_NAME_TO_ID["P"]
ID_OP1 = ATOM_NAME_TO_ID["OP1"]
ID_OP2 = ATOM_NAME_TO_ID["OP2"]
ID_OP3 = ATOM_NAME_TO_ID["OP3"]
ID_O5 = ATOM_NAME_TO_ID["O5'"]
ID_C5 = ATOM_NAME_TO_ID["C5'"]
ID_C4 = ATOM_NAME_TO_ID["C4'"]
ID_O4 = ATOM_NAME_TO_ID["O4'"]
ID_C3 = ATOM_NAME_TO_ID["C3'"]
ID_O3 = ATOM_NAME_TO_ID["O3'"]
ID_C2 = ATOM_NAME_TO_ID["C2'"]
ID_O2 = ATOM_NAME_TO_ID["O2'"]
ID_C1 = ATOM_NAME_TO_ID["C1'"]
ID_N9 = ATOM_NAME_TO_ID["N9"]
ID_N1 = ATOM_NAME_TO_ID["N1"]

BASE_NON_ANCHOR_IDS = (
    ATOM_NAME_TO_ID["C8"], ATOM_NAME_TO_ID["N7"], ATOM_NAME_TO_ID["C5"],
    ATOM_NAME_TO_ID["C6"], ATOM_NAME_TO_ID["N1"], ATOM_NAME_TO_ID["C2"],
    ATOM_NAME_TO_ID["N3"], ATOM_NAME_TO_ID["C4"], ATOM_NAME_TO_ID["N6"],
    ATOM_NAME_TO_ID["O6"], ATOM_NAME_TO_ID["N2"], ATOM_NAME_TO_ID["O2"],
    ATOM_NAME_TO_ID["N4"], ATOM_NAME_TO_ID["O4"], ATOM_NAME_TO_ID["N9"],
)
RIBOSE_SIDE_IDS = (ID_C2, ID_O2, ID_O4)
PHOS_OXY_IDS = (ID_OP1, ID_OP2, ID_OP3)


def _transport_by_frame_out_of_place(
    init_all: torch.Tensor,
    anchor_pos_all: torch.Tensor,
    atom_mask: torch.Tensor,
    residue_index: torch.Tensor,
    anchor_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(sel_atom_indices, new_coords)` for atoms transported via 3-anchor local frames."""
    if not atom_mask.any():
        empty_i = atom_mask.new_empty((0,), dtype=torch.long)
        return empty_i, init_all.new_empty((0, 3))
    valid_res = (anchor_idx >= 0).all(dim=1)
    atom_indices = atom_mask.nonzero(as_tuple=False).squeeze(-1)
    atom_valid = valid_res[residue_index[atom_indices]]
    if not atom_valid.any():
        empty_i = atom_mask.new_empty((0,), dtype=torch.long)
        return empty_i, init_all.new_empty((0, 3))

    a_safe = anchor_idx.clamp_min(0)
    r_init, o_init = build_local_frame(
        init_all[a_safe[:, 0]], init_all[a_safe[:, 1]], init_all[a_safe[:, 2]]
    )
    r_ref, o_ref = build_local_frame(
        anchor_pos_all[a_safe[:, 0]], anchor_pos_all[a_safe[:, 1]], anchor_pos_all[a_safe[:, 2]]
    )
    sel = atom_indices[atom_valid]
    sel_res = residue_index[sel]
    diff = init_all[sel] - o_init[sel_res]
    local = torch.bmm(diff.unsqueeze(1), r_init[sel_res]).squeeze(1)
    new_coords = torch.bmm(local.unsqueeze(1), r_ref[sel_res].transpose(1, 2)).squeeze(1) + o_ref[sel_res]
    return sel, new_coords


def reconstruct_r2_to_all_atom(
    init_all_pos: torch.Tensor,
    refined_r2_pos: torch.Tensor,
    r2_to_all_idx: torch.Tensor,
    atom_name_id: torch.Tensor,
    residue_index: torch.Tensor,
    residue_type_id: torch.Tensor,
    chain_batch_res: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable FP32 full-atom reconstruction `[N_all, 3]` from refined R2 coordinates.

    Supports both single-chain and batched graphs (pass `chain_batch_res` `[L_total]` for batches
    so cross-residue `O3'(i-1)` never crosses chain boundaries).
    """
    with torch.autocast(device_type=init_all_pos.device.type, enabled=False):
        init_f = init_all_pos.float()
        r2_f = refined_r2_pos.float()
        n_all = init_f.shape[0]
        device = init_f.device

        # Step 0: Place refined R2 backbone coordinates out-of-place
        base_pos = init_f.index_copy(0, r2_to_all_idx.long(), r2_f)

        num_res = int(residue_type_id.shape[0])
        if num_res == 0:
            return base_pos

        ridx = residue_index.long()
        aid = atom_name_id.long().clamp(0, 28)
        lookup = torch.full((num_res, 29), -1, dtype=torch.long, device=device)
        lookup[ridx, aid] = torch.arange(n_all, dtype=torch.long, device=device)

        is_r2 = torch.zeros(n_all, dtype=torch.bool, device=device)
        is_r2[r2_to_all_idx.long()] = True

        # 1. Base heavy atoms (non-R2): origin=N9/N1, x=C1', xy=C4'
        is_purine = (residue_type_id.long() == 0) | (residue_type_id.long() == 2)
        base_anchor = torch.where(is_purine, lookup[:, ID_N9], lookup[:, ID_N1])
        base_frame = torch.stack([base_anchor, lookup[:, ID_C1], lookup[:, ID_C4]], dim=1)
        base_mask = (~is_r2) & torch.isin(aid, torch.tensor(BASE_NON_ANCHOR_IDS, device=device))
        sel_base, xyz_base = _transport_by_frame_out_of_place(init_f, base_pos, base_mask, ridx, base_frame)

        # 2. Non-R2 ribose atoms (C2', O2', O4'): 3-point Kabsch frame on (C4', C3', C1')
        rib_anchors = torch.stack([lookup[:, ID_C4], lookup[:, ID_C3], lookup[:, ID_C1]], dim=1)
        rib_mask = (~is_r2) & torch.isin(aid, torch.tensor(RIBOSE_SIDE_IDS, device=device))
        sel_rib = rib_mask.new_empty((0,), dtype=torch.long)
        xyz_rib = init_f.new_empty((0, 3))
        if rib_mask.any():
            valid_res = (rib_anchors >= 0).all(dim=1)
            rib_all_idx = rib_mask.nonzero(as_tuple=False).squeeze(-1)
            atom_valid = valid_res[ridx[rib_all_idx]]
            if atom_valid.any():
                a_safe = rib_anchors.clamp_min(0)
                rot, trans, _ = batched_kabsch_align(init_f[a_safe], base_pos[a_safe])
                sel_rib = rib_all_idx[atom_valid]
                sr = ridx[sel_rib]
                xyz_rib = torch.bmm(init_f[sel_rib].unsqueeze(1), rot[sr].transpose(1, 2)).squeeze(1) + trans[sr].squeeze(1)

        # 3. Phosphate oxygens (OP1, OP2, OP3): cross-res tetrahedral frame (origin=P(i), x=O5'(i), xy=O3'(i-1))
        o3_prev = torch.full((num_res,), -1, dtype=torch.long, device=device)
        if num_res >= 2:
            same_chain = (
                torch.ones(num_res - 1, dtype=torch.bool, device=device)
                if chain_batch_res is None
                else (chain_batch_res[1:] == chain_batch_res[:-1])
            )
            o3_prev[1:] = torch.where(same_chain, lookup[:-1, ID_O3], o3_prev[1:])
        # Fall back to C5'(i) where O3'(i-1) is absent (e.g. 5' terminal nucleotide)
        phos_xy = torch.where(o3_prev >= 0, o3_prev, lookup[:, ID_C5])
        phos_frame = torch.stack([lookup[:, ID_P], lookup[:, ID_O5], phos_xy], dim=1)
        phos_mask = (~is_r2) & torch.isin(aid, torch.tensor(PHOS_OXY_IDS, device=device))
        sel_phos, xyz_phos = _transport_by_frame_out_of_place(init_f, base_pos, phos_mask, ridx, phos_frame)

        # Combine all updated indices out-of-place (100% autograd-safe!)
        out = base_pos
        if sel_base.numel() > 0:
            out = out.index_copy(0, sel_base, xyz_base)
        if sel_rib.numel() > 0:
            out = out.index_copy(0, sel_rib, xyz_rib)
        if sel_phos.numel() > 0:
            out = out.index_copy(0, sel_phos, xyz_phos)

        # Fallback for any rare untouched atom: shift by residue C4' displacement
        handled = is_r2 | base_mask | rib_mask | phos_mask
        if (~handled).any():
            rem = (~handled).nonzero(as_tuple=False).squeeze(-1)
            c4 = lookup[ridx[rem], ID_C4]
            vc4 = c4 >= 0
            if vc4.any():
                rem_v = rem[vc4]
                c4_v = c4[vc4]
                out = out.index_copy(0, rem_v, init_f[rem_v] + (base_pos[c4_v] - init_f[c4_v]))

        return out
