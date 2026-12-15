"""Direct mmCIF -> ABRefine-RNA graph sample loader (zero .pt / zero RNA-FM required).

Produces sample dicts 100% schema-compatible with `prepare_sample_from_pt` & `collate_rna_batch`,
supporting:
  - Paired `(input.cif, native.cif)` loading for local/3090 smoke training & cross-predictor fine-tuning
  - Single `input.cif` loading (`native_cif=None`) for inference, QA gating, and CLI workflows
  - Standard Parkinson/Gelbin/Clowney (1996) covalent bond ideal lengths & 1-2/1-3/1-4 clash exclusion masks
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np
import torch

from abrefine_rna.constants import ATOM_NAME_TO_ID
from abrefine_rna.data.dataset import _build_geometry_tables

RES_NAME_TO_ID: Dict[str, int] = {
    "A": 0, "ADE": 0, "RA": 0, "DA": 0,
    "C": 1, "CYT": 1, "RC": 1, "DC": 1,
    "G": 2, "GUA": 2, "RG": 2, "DG": 2,
    "U": 3, "URA": 3, "RU": 3, "T": 3, "DT": 3,
}

EL_TO_Z: Dict[str, int] = {
    "C": 6, "N": 7, "O": 8, "P": 15, "S": 16, "F": 9, "CL": 17, "BR": 35, "I": 53,
}

# Standard intra-residue covalent bonds & ideal lengths (Clowney/Gelbin/Parkinson 1996)
BACKBONE_BONDS: Tuple[Tuple[str, str, float], ...] = (
    ("P", "OP1", 1.485), ("P", "OP2", 1.485), ("P", "OP3", 1.540), ("P", "O5'", 1.593),
    ("O5'", "C5'", 1.440), ("C5'", "C4'", 1.510),
    ("C4'", "O4'", 1.453), ("C4'", "C3'", 1.524),
    ("O4'", "C1'", 1.414), ("C3'", "O3'", 1.423), ("C3'", "C2'", 1.525),
    ("C2'", "O2'", 1.413), ("C2'", "C1'", 1.528),
)

BASE_BONDS_BY_RES: Dict[int, Tuple[Tuple[str, str, float], ...]] = {
    0: (  # A
        ("C1'", "N9", 1.462), ("N9", "C8", 1.374), ("C8", "N7", 1.312), ("N7", "C5", 1.388),
        ("C5", "C4", 1.383), ("C4", "N9", 1.376), ("C5", "C6", 1.409), ("C6", "N6", 1.335),
        ("C6", "N1", 1.351), ("N1", "C2", 1.338), ("C2", "N3", 1.332), ("N3", "C4", 1.344),
    ),
    1: (  # C
        ("C1'", "N1", 1.468), ("N1", "C2", 1.399), ("C2", "O2", 1.237), ("C2", "N3", 1.356),
        ("N3", "C4", 1.334), ("C4", "N4", 1.337), ("C4", "C5", 1.426), ("C5", "C6", 1.337),
        ("C6", "N1", 1.364),
    ),
    2: (  # G
        ("C1'", "N9", 1.462), ("N9", "C8", 1.374), ("C8", "N7", 1.304), ("N7", "C5", 1.389),
        ("C5", "C4", 1.377), ("C4", "N9", 1.377), ("C5", "C6", 1.415), ("C6", "O6", 1.239),
        ("C6", "N1", 1.393), ("N1", "C2", 1.375), ("C2", "N2", 1.341), ("C2", "N3", 1.327),
        ("N3", "C4", 1.355),
    ),
    3: (  # U
        ("C1'", "N1", 1.468), ("N1", "C2", 1.381), ("C2", "O2", 1.219), ("C2", "N3", 1.373),
        ("N3", "C4", 1.380), ("C4", "O4", 1.232), ("C4", "C5", 1.431), ("C5", "C6", 1.337),
        ("C6", "N1", 1.375),
    ),
}


def _extract_rna_residues(cif_path: Path) -> List[Dict]:
    """Parse canonical RNA nucleotide heavy atoms from an mmCIF structure."""
    st = gemmi.read_structure(str(cif_path))
    if len(st) == 0:
        raise ValueError(f"Empty structure in {cif_path}")
    model0 = st[0]
    residues: List[Dict] = []
    for chain in model0:
        for res in chain:
            rname = res.name.strip().upper()
            if rname not in RES_NAME_TO_ID:
                continue
            rt = RES_NAME_TO_ID[rname]
            atoms: Dict[str, Tuple[np.ndarray, int, float]] = {}
            for atom in res:
                el = atom.element.name.strip().upper()
                if el in ("H", "D"):
                    continue
                an = atom.name.strip().upper()
                if an not in ATOM_NAME_TO_ID or an in atoms:
                    continue
                xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32)
                z = EL_TO_Z.get(el, 6)
                bfac = float(atom.b_iso)
                atoms[an] = (xyz, z, bfac)
            if len(atoms) >= 3:
                residues.append({
                    "chain": chain.name,
                    "seqid": (res.seqid.num, res.seqid.icode),
                    "res_type": rt,
                    "atoms": atoms,
                })
    if not residues:
        raise ValueError(f"No RNA residues found in {cif_path}")
    return residues


def _kabsch_align_np(mobile: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return proper rotation R, translation t, and aligned mobile -> target."""
    mc = mobile.mean(axis=0, keepdims=True)
    tc = target.mean(axis=0, keepdims=True)
    m0 = mobile - mc
    t0 = target - tc
    H = m0.T @ t0
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    aligned = (mobile - mc) @ R.T + tc
    return R, (tc - mc @ R.T).squeeze(0), aligned


def _match_residue_lists(pred_res: List[Dict], nat_res: List[Dict]) -> List[Optional[int]]:
    """Map each predicted residue index to its corresponding native residue index (or None)."""
    if len(pred_res) == len(nat_res) and all(p["res_type"] == n["res_type"] for p, n in zip(pred_res, nat_res)):
        return list(range(len(nat_res)))

    # Match by (chain, seqid) first if identical numbering exists
    nat_by_key = {(r["chain"], r["seqid"]): i for i, r in enumerate(nat_res)}
    if sum(1 for r in pred_res if (r["chain"], r["seqid"]) in nat_by_key) >= int(0.8 * len(pred_res)):
        return [nat_by_key.get((r["chain"], r["seqid"])) for r in pred_res]

    # Sequence alignment fallback via Biopython PairwiseAligner
    id_to_char = {0: "A", 1: "C", 2: "G", 3: "U"}
    seq_p = "".join(id_to_char[r["res_type"]] for r in pred_res)
    seq_n = "".join(id_to_char[r["res_type"]] for r in nat_res)
    from Bio import Align
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq_p, seq_n)[0]
    mapping: List[Optional[int]] = [None] * len(pred_res)
    for (p0, p1), (n0, n1) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(p1 - p0):
            if pred_res[p0 + k]["res_type"] == nat_res[n0 + k]["res_type"]:
                mapping[p0 + k] = n0 + k
    return mapping


def _build_bonds_and_exclusions(
    residues: List[Dict],
    atom_index_by_res: List[Dict[str, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build covalent bond_index, ideal_bond_length, static_edge_index (directed), and 1-2/1-3/1-4 clash exclusions."""
    bonds_u: List[int] = []
    bonds_v: List[int] = []
    bond_lens: List[float] = []
    adj: Dict[int, List[int]] = {}

    def _add_bond(u: int, v: int, d0: float) -> None:
        bonds_u.append(u)
        bonds_v.append(v)
        bond_lens.append(d0)
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    for i, (res, amap) in enumerate(zip(residues, atom_index_by_res)):
        rt = res["res_type"]
        for a, b, d0 in BACKBONE_BONDS:
            if a in amap and b in amap:
                _add_bond(amap[a], amap[b], d0)
        for a, b, d0 in BASE_BONDS_BY_RES.get(rt, ()):
            if a in amap and b in amap:
                _add_bond(amap[a], amap[b], d0)
        if i > 0 and residues[i - 1]["chain"] == res["chain"]:
            prev_map = atom_index_by_res[i - 1]
            if "O3'" in prev_map and "P" in amap:
                # Check reasonable chain continuity (< 4.0 A) so chain breaks aren't bonded
                p_prev = residues[i - 1]["atoms"]["O3'"][0]
                p_curr = res["atoms"]["P"][0]
                if float(np.linalg.norm(p_prev - p_curr)) < 4.0:
                    _add_bond(prev_map["O3'"], amap["P"], 1.607)

    if bonds_u:
        bond_index = torch.tensor([bonds_u, bonds_v], dtype=torch.long)
        ideal_bond_length = torch.tensor(bond_lens, dtype=torch.float32)
        static_edge_index = torch.tensor([bonds_u + bonds_v, bonds_v + bonds_u], dtype=torch.long)
    else:
        bond_index = torch.empty((2, 0), dtype=torch.long)
        ideal_bond_length = torch.empty((0,), dtype=torch.float32)
        static_edge_index = torch.empty((2, 0), dtype=torch.long)

    # Compute 1-2, 1-3, and 1-4 topological exclusions (matching Data_PT_V2 / OpenStructure clash exclusions)
    excl_pairs = set()
    for u, nbrs1 in adj.items():
        for v1 in nbrs1:
            if u < v1:
                excl_pairs.add((u, v1))
            for v2 in adj.get(v1, ()):
                if u < v2:
                    excl_pairs.add((u, v2))
                for v3 in adj.get(v2, ()):
                    if u < v3:
                        excl_pairs.add((u, v3))

    if excl_pairs:
        ex_list = sorted(excl_pairs)
        clash_ex = torch.tensor([[p[0] for p in ex_list], [p[1] for p in ex_list]], dtype=torch.long)
    else:
        clash_ex = torch.empty((2, 0), dtype=torch.long)

    return bond_index, ideal_bond_length, static_edge_index, clash_ex


def prepare_sample_from_cif(
    input_cif: Path,
    native_cif: Optional[Path] = None,
    pdb_id: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """Load an RNA mmCIF pair (or single input mmCIF) into an ABRefine-RNA R1 pure-geometry sample dict."""
    input_cif = Path(input_cif)
    pred_res = _extract_rna_residues(input_cif)

    coords_pred: List[np.ndarray] = []
    zs: List[int] = []
    atom_name_ids: List[int] = []
    res_indices: List[int] = []
    res_types_atom: List[int] = []
    res_types_seq: List[int] = []
    atom_plddts: List[float] = []
    atom_index_by_res: List[Dict[str, int]] = []

    for r_i, res in enumerate(pred_res):
        res_types_seq.append(res["res_type"])
        amap: Dict[str, int] = {}
        # Deterministic canonical atom ordering
        for an in sorted(res["atoms"].keys(), key=lambda name: ATOM_NAME_TO_ID[name]):
            xyz, z, bfac = res["atoms"][an]
            idx = len(coords_pred)
            amap[an] = idx
            coords_pred.append(xyz)
            zs.append(z)
            atom_name_ids.append(ATOM_NAME_TO_ID[an])
            res_indices.append(r_i)
            res_types_atom.append(res["res_type"])
            # Normalize B-factor / pLDDT defensively to [0, 1]
            p_val = bfac / 100.0 if bfac > 1.5 else bfac
            atom_plddts.append(float(np.clip(p_val, 0.0, 1.0)))
        atom_index_by_res.append(amap)

    pos_pred_np = np.stack(coords_pred, axis=0).astype(np.float32)
    n_atoms = pos_pred_np.shape[0]
    L = len(pred_res)

    if native_cif is not None:
        nat_res = _extract_rna_residues(Path(native_cif))
        res_map = _match_residue_lists(pred_res, nat_res)
        pos_gt_raw = pos_pred_np.copy()
        target_mask_np = np.zeros((n_atoms,), dtype=bool)
        for r_i, n_i in enumerate(res_map):
            if n_i is None:
                continue
            nat_atoms = nat_res[n_i]["atoms"]
            for an, a_idx in atom_index_by_res[r_i].items():
                if an in nat_atoms:
                    pos_gt_raw[a_idx] = nat_atoms[an][0]
                    target_mask_np[a_idx] = True

        # Rigidly Kabsch-align native onto predicted frame using matched atoms (exact same convention as Data_PT_V2)
        if int(target_mask_np.sum()) >= 3:
            _, _, aligned_gt = _kabsch_align_np(pos_gt_raw[target_mask_np], pos_pred_np[target_mask_np])
            pos_gt_np = pos_pred_np.copy()
            pos_gt_np[target_mask_np] = aligned_gt.astype(np.float32)
        else:
            pos_gt_np = pos_gt_raw
    else:
        pos_gt_np = pos_pred_np.copy()
        target_mask_np = np.ones((n_atoms,), dtype=bool)

    pos_pred = torch.from_numpy(pos_pred_np)
    pos_gt = torch.from_numpy(pos_gt_np)
    target_mask = torch.from_numpy(target_mask_np)
    centroid = pos_pred.mean(dim=0, keepdim=True)
    pos_pred_c = pos_pred - centroid
    pos_gt_c = pos_gt - centroid
    gt_disp = pos_gt_c - pos_pred_c

    z_t = torch.tensor(zs, dtype=torch.long)
    aid_t = torch.tensor(atom_name_ids, dtype=torch.long)
    res_idx_t = torch.tensor(res_indices, dtype=torch.long)
    rtype_atom_t = torch.tensor(res_types_atom, dtype=torch.long)
    rtype_seq_t = torch.tensor(res_types_seq, dtype=torch.long)
    plddt_t = torch.tensor(atom_plddts, dtype=torch.float32)
    extra = torch.empty((n_atoms, 0), dtype=torch.float32)

    bond_index, ideal_bond_length, static_edge_index, clash_ex = _build_bonds_and_exclusions(
        pred_res, atom_index_by_res
    )
    geom = _build_geometry_tables(aid_t, res_idx_t, rtype_seq_t, r2_mode=False)

    return {
        "pos_pred": pos_pred_c,
        "pos_gt": pos_gt_c,
        "gt_disp": gt_disp,
        "centroid": centroid.squeeze(0),
        "target_mask": target_mask,
        "atomic_numbers": z_t,
        "atom_name_id": aid_t,
        "residue_index": res_idx_t,
        "residue_type_atom": rtype_atom_t,
        "residue_type_seq": rtype_seq_t,
        "atom_plddt": plddt_t,
        "has_confidence": torch.tensor(0.0, dtype=torch.float32),
        "unpaired_atom": torch.full((n_atoms,), 0.5, dtype=torch.float32),
        "extra_node_feat": extra,
        "bond_index": bond_index,
        "ideal_bond_length": ideal_bond_length,
        "clash_exclusion_index": clash_ex,
        "static_edge_index": static_edge_index,
        "base_atom_idx": geom["base_atom_idx"],
        "ribose_atom_idx": geom["ribose_atom_idx"],
        "phos_atom_idx": geom["phos_atom_idx"],
        "angle_triplets": geom["angle_triplets"],
        "angle_type_id": geom["angle_type_id"],
        "r2_to_all_idx": torch.arange(n_atoms, dtype=torch.long),
        "all_pos_pred": pos_pred_c,
        "all_pos_gt": pos_gt_c,
        "all_target_mask": target_mask,
        "all_atom_name_id": aid_t,
        "all_residue_index": res_idx_t,
        "all_bond_index": bond_index,
        "all_ideal_bond_length": ideal_bond_length,
        "all_angle_triplets": geom["angle_triplets"],
        "all_angle_type_id": geom["angle_type_id"],
        "all_clash_exclusion_index": clash_ex,
        "num_all_atoms": n_atoms,
        "num_atoms": n_atoms,
        "num_residues": L,
        "pdb_id": (pdb_id or input_cif.parent.name).upper(),
        "pt_path": str(input_cif),
    }


def write_coords_to_cif(
    in_cif: Path,
    out_cif: Path,
    refined_coords: np.ndarray,
    residue_bfactors: Optional[Sequence[float]] = None,
) -> Dict:
    """Write refined heavy-atom coordinates (and optional per-residue B-factors) back to mmCIF."""
    st = gemmi.read_structure(str(in_cif))
    model0 = st[0]
    atom_idx = 0
    res_idx = 0
    for chain in model0:
        for res in chain:
            rname = res.name.strip().upper()
            if rname not in RES_NAME_TO_ID:
                continue
            seen = {}
            for atom in res:
                el = atom.element.name.strip().upper()
                if el in ("H", "D"):
                    continue
                an = atom.name.strip().upper()
                if an not in ATOM_NAME_TO_ID or an in seen:
                    continue
                seen[an] = atom
            if len(seen) < 3:
                continue
            bfac_val = float(residue_bfactors[res_idx]) if (residue_bfactors is not None and res_idx < len(residue_bfactors)) else None
            for an in sorted(seen.keys(), key=lambda name: ATOM_NAME_TO_ID[name]):
                atom = seen[an]
                xyz = refined_coords[atom_idx]
                atom.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                if bfac_val is not None:
                    atom.b_iso = bfac_val
                atom_idx += 1
            res_idx += 1

    if atom_idx != len(refined_coords):
        raise ValueError(f"Atom count mismatch when writing CIF: wrote {atom_idx} vs {len(refined_coords)}")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out_cif))
    return {"n_atoms": atom_idx, "n_residues": res_idx, "out_cif": str(out_cif)}
