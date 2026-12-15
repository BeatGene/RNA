"""High-throughput Data_PT_V2 Dataset, R1/R2 sample preparation, and Atom-Budget BatchSampler."""

from __future__ import annotations

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, Sampler

try:
    from torch_cluster import radius_graph
except ImportError:
    radius_graph = None

from abrefine_rna.constants import ATOM_NAME_TO_ID, RNAFM_EMBEDDING_DIM

# Precomputed canonical atom IDs for fast tensor indexing
ID_P = ATOM_NAME_TO_ID["P"]
ID_OP1 = ATOM_NAME_TO_ID["OP1"]
ID_OP2 = ATOM_NAME_TO_ID["OP2"]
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

R2_COMMON_IDS = (ID_P, ID_O5, ID_C5, ID_C4, ID_C3, ID_O3, ID_C1)

# Template atom ID tables matching templates/rna_ideal_templates.json EXACTLY
BASE_TEMPLATE_ATOM_IDS = {
    0: [ATOM_NAME_TO_ID[n] for n in ("C1'", "N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4")],
    1: [ATOM_NAME_TO_ID[n] for n in ("C1'", "N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6")],
    2: [ATOM_NAME_TO_ID[n] for n in ("C1'", "N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4")],
    3: [ATOM_NAME_TO_ID[n] for n in ("C1'", "N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6")],
}
RIBOSE_TEMPLATE_ATOM_IDS = [ATOM_NAME_TO_ID[n] for n in ("C1'", "C2'", "C3'", "C4'", "O4'", "O2'", "O3'", "C5'")]
R2_RIBOSE_TEMPLATE_ATOM_IDS = [ATOM_NAME_TO_ID[n] for n in ("C5'", "C4'", "C3'", "O3'", "C1'")]
PHOS_TEMPLATE_ATOM_IDS = [ATOM_NAME_TO_ID[n] for n in ("P", "OP1", "OP2", "O5'")]


def _build_geometry_tables(
    atom_name_id: torch.Tensor,
    residue_index: torch.Tensor,
    residue_type_id: torch.Tensor,
    r2_mode: bool,
) -> Dict[str, torch.Tensor]:
    """Build per-residue rigid-body gather tables and backbone angle triplets in vectorized PyTorch."""
    num_atoms = atom_name_id.shape[0]
    num_res = residue_type_id.shape[0]
    lookup = torch.full((num_res, 29), -1, dtype=torch.long)
    aid = atom_name_id.long().clamp(0, 28)
    ridx = residue_index.long()
    lookup[ridx, aid] = torch.arange(num_atoms, dtype=torch.long)

    # Ribose & Phosphate tables
    is_purine = (residue_type_id == 0) | (residue_type_id == 2)
    base_anchor = torch.where(is_purine, lookup[:, ID_N9], lookup[:, ID_N1])

    if r2_mode:
        # 6-atom R2 ribose+anchor [L, 6]: C5', C4', C3', O3', C1', N9/N1 (locks glycosidic chirality & angles!)
        ribose_atom_idx = torch.cat([lookup[:, R2_RIBOSE_TEMPLATE_ATOM_IDS], base_anchor.unsqueeze(1)], dim=1)
        phos_atom_idx = torch.empty((0, 5), dtype=torch.long)
    else:
        ribose_atom_idx = lookup[:, RIBOSE_TEMPLATE_ATOM_IDS]  # [L, 8]
        # 5-atom cross-residue Phosphate tetrahedron [L, 5]: O3'(i-1), P(i), OP1(i), OP2(i), O5'(i)
        o3_prev = torch.full((num_res,), -1, dtype=torch.long)
        if num_res >= 2:
            o3_prev[1:] = lookup[:-1, ID_O3]
        phos_atom_idx = torch.cat([o3_prev.unsqueeze(1), lookup[:, PHOS_TEMPLATE_ATOM_IDS]], dim=1)

    # Base + C1' table [L, 12] (R1 only)
    if r2_mode:
        base_atom_idx = torch.empty((0, 12), dtype=torch.long)
    else:
        base_atom_idx = torch.full((num_res, 12), -1, dtype=torch.long)
        for rtype_val, atom_ids in BASE_TEMPLATE_ATOM_IDS.items():
            rmask = residue_type_id == rtype_val
            if rmask.any():
                k = len(atom_ids)
                base_atom_idx[rmask, :k] = lookup[rmask][:, atom_ids]

    # Backbone & cross-residue angle triplets [3, A] + angle_type_id [A]
    triplets = []
    atypes = []

    def _add_angle(a1: torch.Tensor, a2: torch.Tensor, a3: torch.Tensor, type_id: int) -> None:
        valid = (a1 >= 0) & (a2 >= 0) & (a3 >= 0)
        if valid.any():
            triplets.append(torch.stack([a1[valid], a2[valid], a3[valid]], dim=0))
            atypes.append(torch.full((int(valid.sum().item()),), type_id, dtype=torch.long))

    if num_res >= 2:
        # 0: C3'(i) - O3'(i) - P(i+1)
        _add_angle(lookup[:-1, ID_C3], lookup[:-1, ID_O3], lookup[1:, ID_P], 0)
        # 1: O3'(i) - P(i+1) - O5'(i+1)
        _add_angle(lookup[:-1, ID_O3], lookup[1:, ID_P], lookup[1:, ID_O5], 1)
        # 7 & 8: O3'(i) - P(i+1) - OP1/OP2(i+1) (R1 only; R2 places OP1/OP2 via cross-res frame!)
        _add_angle(lookup[:-1, ID_O3], lookup[1:, ID_P], lookup[1:, ID_OP1], 7)
        _add_angle(lookup[:-1, ID_O3], lookup[1:, ID_P], lookup[1:, ID_OP2], 8)

    # 2..5: intra-residue backbone angles
    _add_angle(lookup[:, ID_P], lookup[:, ID_O5], lookup[:, ID_C5], 2)
    _add_angle(lookup[:, ID_O5], lookup[:, ID_C5], lookup[:, ID_C4], 3)
    _add_angle(lookup[:, ID_C5], lookup[:, ID_C4], lookup[:, ID_C3], 4)
    _add_angle(lookup[:, ID_C4], lookup[:, ID_C3], lookup[:, ID_O3], 5)
    # 9, 10: true covalent glycosidic junction angles O4'-C1'-N, C2'-C1'-N
    # (C4'-C1'-N is non-bonded across the ribose ring ~120-135 deg and is already governed by dual-pucker R2-ribose RB!)
    _add_angle(lookup[:, ID_O4], lookup[:, ID_C1], base_anchor, 9)
    _add_angle(lookup[:, ID_C2], lookup[:, ID_C1], base_anchor, 10)

    if triplets:
        angle_triplets = torch.cat(triplets, dim=1)
        angle_type_id = torch.cat(atypes, dim=0)
    else:
        angle_triplets = torch.empty((3, 0), dtype=torch.long)
        angle_type_id = torch.empty((0,), dtype=torch.long)

    return {
        "base_atom_idx": base_atom_idx,
        "ribose_atom_idx": ribose_atom_idx,
        "phos_atom_idx": phos_atom_idx,
        "angle_triplets": angle_triplets,
        "angle_type_id": angle_type_id,
    }


def _remap_edge_subset(
    edge_index: torch.Tensor,
    old_to_new: torch.Tensor,
    edge_values: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if edge_index.numel() == 0:
        return edge_index, edge_values
    u = old_to_new[edge_index[0]]
    v = old_to_new[edge_index[1]]
    keep = (u >= 0) & (v >= 0)
    new_edges = torch.stack([u[keep], v[keep]], dim=0)
    new_vals = edge_values[keep] if edge_values is not None else None
    return new_edges, new_vals


def prepare_sample_from_pt(
    pt_path: Path,
    representation: str = "r1",
    use_rnafm: bool = True,
    use_confidence: bool = True,
    near_native_prob: float = 0.0,
    near_native_noise_std: float = 0.08,
    confidence_dropout_prob: float = 0.0,
    is_train: bool = False,
) -> Dict[str, torch.Tensor]:
    """Load one Data_PT_V2 `.pt` file into a clean standardized R1 or R2 sample dict."""
    raw = torch.load(pt_path, map_location="cpu", weights_only=True)
    r2_mode = representation == "r2"

    pos_gt_all = torch.nan_to_num(raw["pos"].float(), nan=0.0, posinf=0.0, neginf=0.0)
    pos_pred_all = torch.nan_to_num(raw["pos_pred"].float(), nan=0.0, posinf=0.0, neginf=0.0)
    target_mask_all = raw["target_mask"].bool().reshape(-1)
    z_all = raw["atomic_numbers"].long().reshape(-1)
    atom_name_all = raw["atom_name_id"].long().reshape(-1)
    res_idx_all = raw["residue_index"].long().reshape(-1)
    res_type_seq = raw["residue_type_id"].long().reshape(-1)  # [L]
    res_type_all = res_type_seq[res_idx_all]  # [N_all]
    plddt_all = torch.nan_to_num(raw["atom_plddt"].float().reshape(-1), nan=0.5).clamp(0.0, 1.0)

    # Optional near-native / identity protection augmentation (train only)
    has_conf_val = 1.0
    if is_train and near_native_prob > 0.0 and random.random() < near_native_prob:
        # Use native coordinates + tiny thermal jitter as input, keeping target_mask intact
        jitter = torch.randn_like(pos_gt_all) * near_native_noise_std
        pos_pred_all = torch.where(target_mask_all.unsqueeze(-1), pos_gt_all + jitter, pos_pred_all)
        plddt_all = torch.full_like(plddt_all, 0.95)

    # Optional confidence dropout (prepares for MD/perturbed decoys without Protenix confidence)
    if is_train and confidence_dropout_prob > 0.0 and random.random() < confidence_dropout_prob:
        has_conf_val = 0.0
        plddt_all = torch.full_like(plddt_all, 0.5)

    # Optional structural unpairedness proxy from contact_probs (1 - max_nonlocal_contact)
    L = res_type_seq.shape[0]
    unpaired_res = torch.full((L,), 0.5, dtype=torch.float32)
    if "contact_probs" in raw and raw["contact_probs"].shape == (L, L):
        cp = raw["contact_probs"].float()
        idx_l = torch.arange(L)
        nonlocal_mask = (idx_l.unsqueeze(0) - idx_l.unsqueeze(1)).abs() >= 3
        cp_nl = torch.where(nonlocal_mask, cp, torch.zeros_like(cp))
        max_contact = cp_nl.max(dim=1).values.clamp(0.0, 1.0)
        unpaired_res = 1.0 - max_contact

    # Node selection: R1 (all heavy atoms) vs R2 (8 core backbone + purine N9 / pyrimidine N1 atoms)
    n_all = pos_pred_all.shape[0]
    if r2_mode:
        is_common = torch.isin(atom_name_all, torch.tensor(R2_COMMON_IDS, dtype=torch.long))
        is_purine_atom = (res_type_all == 0) | (res_type_all == 2)
        is_anchor = (is_purine_atom & (atom_name_all == ID_N9)) | ((~is_purine_atom) & (atom_name_all == ID_N1))
        r2_mask = is_common | is_anchor
        sel_idx = r2_mask.nonzero(as_tuple=False).squeeze(-1)
        old_to_new = torch.full((n_all,), -1, dtype=torch.long)
        old_to_new[sel_idx] = torch.arange(sel_idx.shape[0], dtype=torch.long)

        pos_pred = pos_pred_all[sel_idx]
        pos_gt = pos_gt_all[sel_idx]
        target_mask = target_mask_all[sel_idx]
        z = z_all[sel_idx]
        atom_name_id = atom_name_all[sel_idx]
        res_idx = res_idx_all[sel_idx]
        res_type_atom = res_type_all[sel_idx]
        plddt = plddt_all[sel_idx]
        bond_index, ideal_bond_length = _remap_edge_subset(
            raw["geometry_bond_index"].long(), old_to_new, raw["ideal_bond_length"].float()
        )
        clash_ex, _ = _remap_edge_subset(raw["clash_exclusion_index"].long(), old_to_new)
        static_edge_index, _ = _remap_edge_subset(raw["edge_index"].long(), old_to_new)
    else:
        sel_idx = torch.arange(n_all, dtype=torch.long)
        pos_pred = pos_pred_all
        pos_gt = pos_gt_all
        target_mask = target_mask_all
        z = z_all
        atom_name_id = atom_name_all
        res_idx = res_idx_all
        res_type_atom = res_type_all
        plddt = plddt_all
        bond_index = raw["geometry_bond_index"].long()
        ideal_bond_length = raw["ideal_bond_length"].float()
        clash_ex = raw["clash_exclusion_index"].long()
        static_edge_index = raw["edge_index"].long()

    # Center coordinates on pos_pred centroid for numerical conditioning
    centroid = pos_pred.mean(dim=0, keepdim=True)
    pos_pred_c = pos_pred - centroid
    pos_gt_c = pos_gt - centroid
    gt_disp = pos_gt_c - pos_pred_c

    # Build optional extra node features (RNA-FM 640d + pLDDT + has_confidence + unpaired_proxy)
    extra_parts = []
    if use_rnafm:
        rnafm_res = torch.nan_to_num(raw["rnafm_embedding"].float(), nan=0.0, posinf=0.0, neginf=0.0)  # [L, 640]
        extra_parts.append(rnafm_res[res_idx])
    if use_confidence:
        hc = torch.full((pos_pred.shape[0], 1), has_conf_val, dtype=torch.float32)
        unp = unpaired_res[res_idx].unsqueeze(-1)
        extra_parts.append(torch.cat([plddt.unsqueeze(-1), hc, unp], dim=-1))
    extra_node_feat = torch.cat(extra_parts, dim=-1) if extra_parts else torch.empty((pos_pred.shape[0], 0), dtype=torch.float32)

    geom = _build_geometry_tables(atom_name_id, res_idx, res_type_seq, r2_mode=r2_mode)
    # In R2 mode also build full-atom angle triplets so differentiable all-atom reconstruction can enforce
    # O4'-C1'-N, C2'-C1'-N, and O4'-C1'/C2'-C1' ribose ring geometry directly!
    if r2_mode:
        all_geom = _build_geometry_tables(atom_name_all, res_idx_all, res_type_seq, r2_mode=False)
        all_bond_index = raw["geometry_bond_index"].long()
        all_ideal_bond_length = raw["ideal_bond_length"].float()
        all_angle_triplets = all_geom["angle_triplets"]
        all_angle_type_id = all_geom["angle_type_id"]
    else:
        all_bond_index = bond_index
        all_ideal_bond_length = ideal_bond_length
        all_angle_triplets = geom["angle_triplets"]
        all_angle_type_id = geom["angle_type_id"]

    return {
        "pos_pred": pos_pred_c,
        "pos_gt": pos_gt_c,
        "gt_disp": gt_disp,
        "centroid": centroid.squeeze(0),
        "target_mask": target_mask,
        "atomic_numbers": z,
        "atom_name_id": atom_name_id,
        "residue_index": res_idx,
        "residue_type_atom": res_type_atom,
        "residue_type_seq": res_type_seq,
        "atom_plddt": plddt,
        "has_confidence": torch.tensor(has_conf_val, dtype=torch.float32),
        "unpaired_atom": unpaired_res[res_idx],
        "extra_node_feat": extra_node_feat,
        "bond_index": bond_index,
        "ideal_bond_length": ideal_bond_length,
        "clash_exclusion_index": clash_ex,
        "static_edge_index": static_edge_index,
        "base_atom_idx": geom["base_atom_idx"],
        "ribose_atom_idx": geom["ribose_atom_idx"],
        "phos_atom_idx": geom["phos_atom_idx"],
        "angle_triplets": geom["angle_triplets"],
        "angle_type_id": geom["angle_type_id"],
        "r2_to_all_idx": sel_idx,
        # Keep centered all-atom info for differentiable R2 full-atom reconstruction & bond/angle/clash loss!
        "all_pos_pred": pos_pred_all - centroid,
        "all_pos_gt": pos_gt_all - centroid,
        "all_target_mask": target_mask_all,
        "all_atom_name_id": atom_name_all,
        "all_residue_index": res_idx_all,
        "all_bond_index": all_bond_index,
        "all_ideal_bond_length": all_ideal_bond_length,
        "all_angle_triplets": all_angle_triplets,
        "all_angle_type_id": all_angle_type_id,
        "all_clash_exclusion_index": raw["clash_exclusion_index"].long(),
        "num_all_atoms": n_all,
        "num_atoms": pos_pred.shape[0],
        "num_residues": L,
        "pdb_id": str(raw.get("native_structure_id", pt_path.parents[1].name)).upper(),
        "pt_path": str(pt_path),
    }


def collate_rna_batch(samples: List[Dict]) -> Dict:
    """Collate list of RNA sample dicts into a single PyG-style batched dict with offset indices."""
    atom_offset = 0
    all_atom_offset = 0
    res_offset = 0

    cat_keys = [
        "pos_pred", "pos_gt", "gt_disp", "target_mask",
        "atomic_numbers", "atom_name_id", "residue_type_atom",
        "residue_type_seq", "atom_plddt", "unpaired_atom", "extra_node_feat",
        "ideal_bond_length", "angle_type_id",
        "all_pos_pred", "all_pos_gt", "all_target_mask", "all_atom_name_id",
        "all_ideal_bond_length", "all_angle_type_id",
    ]
    out: Dict = {k: [] for k in cat_keys}
    out["batch"] = []
    out["all_batch"] = []
    out["res_batch"] = []
    out["residue_index"] = []
    out["all_residue_index"] = []
    out["r2_to_all_idx"] = []
    out["has_confidence"] = []
    out["bond_index"] = []
    out["all_bond_index"] = []
    out["clash_exclusion_index"] = []
    out["all_clash_exclusion_index"] = []
    out["static_edge_index"] = []
    out["base_atom_idx"] = []
    out["ribose_atom_idx"] = []
    out["phos_atom_idx"] = []
    out["angle_triplets"] = []
    out["all_angle_triplets"] = []
    out["pdb_ids"] = []
    out["pt_paths"] = []
    out["num_atoms_list"] = []
    out["num_residues_list"] = []

    def _shift_idx(t: torch.Tensor, offset: int) -> torch.Tensor:
        if t.numel() == 0:
            return t
        return torch.where(t >= 0, t + offset, t)

    for g_idx, s in enumerate(samples):
        n_a = int(s["num_atoms"])
        n_all = int(s["num_all_atoms"])
        n_r = int(s["num_residues"])
        for k in cat_keys:
            out[k].append(s[k])
        out["batch"].append(torch.full((n_a,), g_idx, dtype=torch.long))
        out["all_batch"].append(torch.full((n_all,), g_idx, dtype=torch.long))
        out["res_batch"].append(torch.full((n_r,), g_idx, dtype=torch.long))
        out["residue_index"].append(s["residue_index"] + res_offset)
        out["all_residue_index"].append(s["all_residue_index"] + res_offset)
        out["r2_to_all_idx"].append(s["r2_to_all_idx"] + all_atom_offset)
        out["has_confidence"].append(s["has_confidence"])
        out["bond_index"].append(s["bond_index"] + atom_offset)
        out["all_bond_index"].append(s["all_bond_index"] + all_atom_offset)
        out["clash_exclusion_index"].append(s["clash_exclusion_index"] + atom_offset)
        out["all_clash_exclusion_index"].append(s["all_clash_exclusion_index"] + all_atom_offset)
        out["static_edge_index"].append(s["static_edge_index"] + atom_offset)
        out["base_atom_idx"].append(_shift_idx(s["base_atom_idx"], atom_offset))
        out["ribose_atom_idx"].append(_shift_idx(s["ribose_atom_idx"], atom_offset))
        out["phos_atom_idx"].append(_shift_idx(s["phos_atom_idx"], atom_offset))
        out["angle_triplets"].append(s["angle_triplets"] + atom_offset)
        out["all_angle_triplets"].append(s["all_angle_triplets"] + all_atom_offset)
        out["pdb_ids"].append(s["pdb_id"])
        out["pt_paths"].append(s["pt_path"])
        out["num_atoms_list"].append(n_a)
        out["num_residues_list"].append(n_r)

        atom_offset += n_a
        all_atom_offset += n_all
        res_offset += n_r

    for k in cat_keys + ["batch", "all_batch", "res_batch", "residue_index", "all_residue_index", "r2_to_all_idx", "base_atom_idx", "ribose_atom_idx", "phos_atom_idx"]:
        out[k] = torch.cat(out[k], dim=0)
    for k in ("bond_index", "all_bond_index", "clash_exclusion_index", "all_clash_exclusion_index", "static_edge_index", "angle_triplets", "all_angle_triplets"):
        out[k] = torch.cat(out[k], dim=1)
    out["has_confidence"] = torch.stack(out["has_confidence"], dim=0)
    return out


def _radius_graph_torch(
    pos: torch.Tensor,
    batch: torch.Tensor,
    max_radius: float,
    max_neighbors: int,
) -> torch.Tensor:
    """Pure-PyTorch GPU/CPU fallback for radius_graph (chunked for large RNAs to cap VRAM)."""
    device = pos.device
    pos_f = pos.float()
    all_src: List[torch.Tensor] = []
    all_dst: List[torch.Tensor] = []
    r_val = float(max_radius)
    k_max = int(max_neighbors)

    for b_id in torch.unique(batch):
        idx = (batch == b_id).nonzero(as_tuple=False).squeeze(-1)
        n_b = int(idx.shape[0])
        if n_b < 2:
            continue
        p = pos_f[idx]
        k = min(k_max, n_b - 1)
        chunk = 1024 if n_b > 2048 else n_b
        for start in range(0, n_b, chunk):
            end = min(n_b, start + chunk)
            dmat = torch.cdist(p[start:end], p)  # [C, n_b]
            # Mask self-loops
            rows = torch.arange(start, end, device=device)
            dmat[torch.arange(end - start, device=device), rows] = 1e6
            vals, nbrs = torch.topk(dmat, k=k, dim=1, largest=False)
            keep = vals <= r_val
            if keep.any():
                dst_loc = rows.unsqueeze(1).expand_as(nbrs)[keep]
                src_loc = nbrs[keep]
                all_src.append(idx[src_loc])
                all_dst.append(idx[dst_loc])
    if not all_src:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.stack([torch.cat(all_src, dim=0), torch.cat(all_dst, dim=0)], dim=0)


def build_dynamic_edges_gpu(
    pos: torch.Tensor,
    batch: torch.Tensor,
    max_radius: float = 9.0,
    max_neighbors: int = 24,
    static_edge_index: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast GPU on-the-fly radius graph construction (with pure-PyTorch fallback when torch_cluster is absent)."""
    if radius_graph is not None:
        dyn = radius_graph(
            pos.float(),
            r=float(max_radius),
            batch=batch,
            loop=False,
            max_num_neighbors=int(max_neighbors),
        )
    else:
        dyn = _radius_graph_torch(pos, batch, max_radius=float(max_radius), max_neighbors=int(max_neighbors))
    if static_edge_index is None or static_edge_index.numel() == 0:
        return dyn
    # Merge static covalent edges + dynamic radius edges and deduplicate via fast 1D hash
    merged = torch.cat([static_edge_index, dyn], dim=1)
    n = int(pos.shape[0]) + 1
    keys = merged[0].long() * n + merged[1].long()
    uniq_keys = torch.unique(keys)
    src = torch.div(uniq_keys, n, rounding_mode="floor")
    dst = uniq_keys - src * n
    return torch.stack([src, dst], dim=0)


class RNARefinementDataset(Dataset):
    """Dataset over Data_PT_V2 supporting manifest filtering, PDB-balanced subsampling, and RAM cache."""

    def __init__(
        self,
        pt_paths: Sequence[Path],
        lengths: Optional[Sequence[int]] = None,
        representation: str = "r1",
        use_rnafm: bool = True,
        use_confidence: bool = True,
        near_native_prob: float = 0.0,
        confidence_dropout_prob: float = 0.0,
        is_train: bool = False,
        cache_in_ram: bool = False,
    ) -> None:
        self.pt_paths = [Path(p) for p in pt_paths]
        self.lengths = list(lengths) if lengths is not None else [100] * len(self.pt_paths)
        self.representation = representation
        self.use_rnafm = use_rnafm
        self.use_confidence = use_confidence
        self.near_native_prob = near_native_prob
        self.confidence_dropout_prob = confidence_dropout_prob
        self.is_train = is_train
        self.cache_in_ram = cache_in_ram
        self._cache: Dict[int, Dict] = {}

        if self.cache_in_ram:
            for idx in range(len(self.pt_paths)):
                self._cache[idx] = self._load(idx)

    def _load(self, idx: int) -> Dict:
        return prepare_sample_from_pt(
            self.pt_paths[idx],
            representation=self.representation,
            use_rnafm=self.use_rnafm,
            use_confidence=self.use_confidence,
            near_native_prob=self.near_native_prob,
            confidence_dropout_prob=self.confidence_dropout_prob,
            is_train=self.is_train,
        )

    def __len__(self) -> int:
        return len(self.pt_paths)

    def __getitem__(self, idx: int) -> Dict:
        if self.cache_in_ram and idx in self._cache:
            return self._cache[idx]
        return self._load(idx)


class AtomBudgetBatchSampler(Sampler[List[int]]):
    """Length-bucketed dynamic batch sampler packing graphs up to `max_atoms_per_batch`.

    Eliminates long/short chain straggler effect while maximizing H20 GPU occupancy.
    """

    def __init__(
        self,
        est_atoms: Sequence[int],
        max_atoms_per_batch: int = 16000,
        max_samples_per_batch: int = 16,
        bucket_size: int = 64,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.est_atoms = [max(1, int(a)) for a in est_atoms]
        self.max_atoms = int(max_atoms_per_batch)
        self.max_samples = int(max_samples_per_batch)
        self.bucket_size = int(bucket_size)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_batches(self) -> List[List[int]]:
        n = len(self.est_atoms)
        indices = list(range(n))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(indices)

        # Sort within mega-buckets by estimated atom count
        sorted_indices: List[int] = []
        for start in range(0, n, self.bucket_size):
            chunk = indices[start : start + self.bucket_size]
            chunk.sort(key=lambda i: self.est_atoms[i])
            sorted_indices.extend(chunk)

        batches: List[List[int]] = []
        cur_batch: List[int] = []
        cur_atoms = 0
        for idx in sorted_indices:
            a = self.est_atoms[idx]
            if cur_batch and (cur_atoms + a > self.max_atoms or len(cur_batch) >= self.max_samples):
                batches.append(cur_batch)
                cur_batch = []
                cur_atoms = 0
            cur_batch.append(idx)
            cur_atoms += a
        if cur_batch:
            batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[List[int]]:
        yield from self._build_batches()

    def __len__(self) -> int:
        return len(self._build_batches())
