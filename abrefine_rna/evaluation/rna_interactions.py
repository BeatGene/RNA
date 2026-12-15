"""N2: Self-Contained High-Precision RNA Interaction Network Fidelity (INF) & Backbone Conformation Evaluator.

Zero external binary dependencies (pure Python + NumPy + gemmi). Implements standard nucleic-acid
geometric criteria (Parisien et al. 2009 RNA 15:1875-1885; Leontis & Westhof 2001; Altona-Sundaralingam 1972):
  - `INF_WC`:    Canonical Watson-Crick (A-U, G-C) + canonical wobble (G-U) base-pair fidelity
  - `INF_NWC`:   Non-canonical base-pair fidelity (Hoogsteen / Sugar-edge / non-WC polar H-bonds)
  - `INF_STACK`: Pi-Pi base-stacking interaction fidelity
  - `INF_all`:   Combined interaction network fidelity across WC + NWC + STACK
  - Sugar pucker (`C3'-endo` / `C2'-endo` via Altona-Sundaralingam pseudorotation phase P) match rate
  - 6 RNA backbone torsions (alpha, beta, gamma, delta, epsilon, zeta) + glycosidic chi MCQ MAE (deg)
  - Fine-grained covalent bond / backbone angle / steric clash violation statistics + C3' & all-atom RMSD
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np

from abrefine_rna.data.cif_loader import (
    BACKBONE_BONDS,
    BASE_BONDS_BY_RES,
    RES_NAME_TO_ID,
    _extract_rna_residues,
    _kabsch_align_np,
    _match_residue_lists,
)

ID_TO_BASE = {0: "A", 1: "C", 2: "G", 3: "U"}

# Canonical Watson-Crick & Wobble G-U signature H-bond atom pairs (unordered base types)
CANONICAL_WC_HBONDS: Dict[Tuple[str, str], List[Tuple[str, str]]] = {
    ("A", "U"): [("N1", "N3"), ("N6", "O4")],
    ("U", "A"): [("N3", "N1"), ("O4", "N6")],
    ("G", "C"): [("N1", "N3"), ("O6", "N4"), ("N2", "O2")],
    ("C", "G"): [("N3", "N1"), ("N4", "O6"), ("O2", "N2")],
    ("G", "U"): [("O6", "N3"), ("N1", "O2")],
    ("U", "G"): [("N3", "O6"), ("O2", "N1")],
}

# Polar base + sugar-edge O2' H-bond donors/acceptors for NWC pairing detection
POLAR_HBOND_ATOMS: Dict[str, Tuple[str, ...]] = {
    "A": ("N1", "N6", "N7", "N3", "O2'"),
    "C": ("N3", "O2", "N4", "O2'"),
    "G": ("N1", "O6", "N2", "N7", "N3", "O2'"),
    "U": ("N3", "O2", "O4", "O2'"),
}

RING6_ATOMS = ("N1", "C2", "N3", "C4", "C5", "C6")
IDEAL_BACKBONE_ANGLES = (
    ("C3'", "O3'", "P_next", 120.1),
    ("O3'_prev", "P", "O5'", 104.0),
    ("P", "O5'", "C5'", 120.9),
    ("O5'", "C5'", "C4'", 111.5),
    ("C5'", "C4'", "C3'", 115.8),
    ("C4'", "C3'", "O3'", 112.5),
)


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return float("nan")
    b1n = b1 / n1
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return math.degrees(math.atan2(float(np.dot(np.cross(b1n, v), w)), float(np.dot(v, w))))


def _angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    v1 = p0 - p1
    v2 = p2 - p1
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-8:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))


def _circ_diff_deg(a: float, b: float) -> float:
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return float(d)


def compute_inf(pred_set: Set[Tuple[int, int]], ref_set: Set[Tuple[int, int]]) -> float:
    """Parisien et al. (2009) Interaction Network Fidelity = sqrt(PPV * STY) in [0, 1]."""
    if len(ref_set) == 0:
        return float("nan")
    if len(pred_set) == 0:
        return 0.0
    tp = len(pred_set & ref_set)
    if tp == 0:
        return 0.0
    ppv = tp / float(len(pred_set))
    sty = tp / float(len(ref_set))
    return float(math.sqrt(ppv * sty))


def extract_rna_annotations(residues: List[Dict]) -> Dict:
    """Extract WC pairs, NWC pairs, Pi-Pi stacks, sugar puckers, torsions, and stereochem stats from residues."""
    L = len(residues)
    ring_centers = np.zeros((L, 3), dtype=np.float64)
    ring_normals = np.zeros((L, 3), dtype=np.float64)
    ring_valid = np.zeros((L,), dtype=bool)
    base_codes = [ID_TO_BASE.get(r["res_type"], "N") for r in residues]

    for i, res in enumerate(residues):
        am = res["atoms"]
        if all(a in am for a in RING6_ATOMS):
            pts = np.stack([am[a][0].astype(np.float64) for a in RING6_ATOMS], axis=0)
            ring_centers[i] = pts.mean(axis=0)
            v1 = pts[3] - pts[1]  # C4 - C2
            v2 = pts[5] - pts[1]  # C6 - C2
            n = np.cross(v1, v2)
            nn = float(np.linalg.norm(n))
            if nn > 1e-6:
                ring_normals[i] = n / nn
                ring_valid[i] = True

    wc_pairs: Set[Tuple[int, int]] = set()
    nwc_pairs: Set[Tuple[int, int]] = set()
    stacks: Set[Tuple[int, int]] = set()

    # Vectorized pairwise ring distances & normal coplanarity
    if L >= 2:
        diff = ring_centers[:, None, :] - ring_centers[None, :, :]
        d_cent = np.sqrt(np.sum(diff * diff, axis=-1))
        abs_cos = np.abs(ring_normals @ ring_normals.T)
        vert = np.abs(np.sum(diff * ring_normals[:, None, :], axis=-1))
        lat = np.sqrt(np.maximum(0.0, d_cent * d_cent - vert * vert))

        # 1. Base stacking (Pi-Pi)
        st_i, st_j = np.where(
            np.triu(
                ring_valid[:, None] & ring_valid[None, :]
                & (d_cent >= 2.75) & (d_cent <= 4.75)
                & (abs_cos >= 0.70)
                & (vert >= 2.40) & (vert <= 4.50)
                & (lat <= 3.30),
                k=1,
            )
        )
        for i, j in zip(st_i.tolist(), st_j.tolist()):
            stacks.add((i, j))

        # 2. Base pairing (WC & NWC, |i-j| >= 3, roughly coplanar rings)
        bp_i, bp_j = np.where(
            np.triu(
                ring_valid[:, None] & ring_valid[None, :]
                & (d_cent >= 4.0) & (d_cent <= 12.5)
                & (abs_cos >= 0.65)
                & (vert <= 2.75),
                k=3,
            )
        )
        for i, j in zip(bp_i.tolist(), bp_j.tolist()):
            bi, bj = base_codes[i], base_codes[j]
            ami, amj = residues[i]["atoms"], residues[j]["atoms"]

            # Check canonical WC / G-U wobble first
            wc_spec = CANONICAL_WC_HBONDS.get((bi, bj))
            is_wc = False
            if wc_spec is not None:
                wc_hits = 0
                for a1, a2 in wc_spec:
                    if a1 in ami and a2 in amj:
                        d = float(np.linalg.norm(ami[a1][0] - amj[a2][0]))
                        if 2.35 <= d <= 3.60:
                            wc_hits += 1
                if wc_hits >= 2:
                    is_wc = True

            if is_wc:
                wc_pairs.add((i, j))
                continue

            # Otherwise check NWC (>= 2 polar base/O2' H-bonds within 2.35-3.55 A)
            pi_atoms = [ami[a][0] for a in POLAR_HBOND_ATOMS.get(bi, ()) if a in ami]
            pj_atoms = [amj[a][0] for a in POLAR_HBOND_ATOMS.get(bj, ()) if a in amj]
            if pi_atoms and pj_atoms:
                arr_i = np.stack(pi_atoms, axis=0)
                arr_j = np.stack(pj_atoms, axis=0)
                dmat_hb = np.linalg.norm(arr_i[:, None, :] - arr_j[None, :, :], axis=-1)
                if int(np.sum((dmat_hb >= 2.35) & (dmat_hb <= 3.55))) >= 2:
                    nwc_pairs.add((i, j))

    # 3. Sugar pucker classification (Altona-Sundaralingam 1972 pseudorotation phase P)
    puckers: List[Optional[str]] = []
    s36, s72 = math.sin(math.radians(36.0)), math.sin(math.radians(72.0))
    for res in residues:
        am = res["atoms"]
        if all(a in am for a in ("C1'", "C2'", "C3'", "C4'", "O4'")):
            c1, c2, c3, c4, o4 = (am[a][0].astype(np.float64) for a in ("C1'", "C2'", "C3'", "C4'", "O4'"))
            nu0 = _dihedral_deg(c4, o4, c1, c2)
            nu1 = _dihedral_deg(o4, c1, c2, c3)
            nu2 = _dihedral_deg(c1, c2, c3, c4)
            nu3 = _dihedral_deg(c2, c3, c4, o4)
            nu4 = _dihedral_deg(c3, c4, o4, c1)
            if abs(nu2) < 1e-4:
                puckers.append("other")
            else:
                P = math.degrees(math.atan(((nu4 + nu1) - (nu3 + nu0)) / (2.0 * nu2 * (s36 + s72))))
                if nu2 < 0:
                    P += 180.0
                P = P % 360.0
                if P <= 54.0 or P >= 306.0:
                    puckers.append("C3'-endo")
                elif 126.0 <= P <= 216.0:
                    puckers.append("C2'-endo")
                else:
                    puckers.append("other")
        else:
            puckers.append(None)

    # 4. Backbone torsions (alpha, beta, gamma, delta, epsilon, zeta) + glycosidic chi
    torsions: List[Dict[str, float]] = []
    for i, res in enumerate(residues):
        am = res["atoms"]
        prev_am = residues[i - 1]["atoms"] if (i > 0 and residues[i - 1]["chain"] == res["chain"]) else {}
        next_am = residues[i + 1]["atoms"] if (i + 1 < L and residues[i + 1]["chain"] == res["chain"]) else {}
        t: Dict[str, float] = {}
        if "O3'" in prev_am and all(a in am for a in ("P", "O5'", "C5'")):
            if np.linalg.norm(prev_am["O3'"][0] - am["P"][0]) < 2.8:
                t["alpha"] = _dihedral_deg(prev_am["O3'"][0], am["P"][0], am["O5'"][0], am["C5'"][0])
        if all(a in am for a in ("P", "O5'", "C5'", "C4'")):
            t["beta"] = _dihedral_deg(am["P"][0], am["O5'"][0], am["C5'"][0], am["C4'"][0])
        if all(a in am for a in ("O5'", "C5'", "C4'", "C3'")):
            t["gamma"] = _dihedral_deg(am["O5'"][0], am["C5'"][0], am["C4'"][0], am["C3'"][0])
        if all(a in am for a in ("C5'", "C4'", "C3'", "O3'")):
            t["delta"] = _dihedral_deg(am["C5'"][0], am["C4'"][0], am["C3'"][0], am["O3'"][0])
        if all(a in am for a in ("C4'", "C3'", "O3'")) and "P" in next_am:
            if np.linalg.norm(am["O3'"][0] - next_am["P"][0]) < 2.8:
                t["epsilon"] = _dihedral_deg(am["C4'"][0], am["C3'"][0], am["O3'"][0], next_am["P"][0])
        if all(a in am for a in ("C3'", "O3'")) and all(a in next_am for a in ("P", "O5'")):
            if np.linalg.norm(am["O3'"][0] - next_am["P"][0]) < 2.8:
                t["zeta"] = _dihedral_deg(am["C3'"][0], am["O3'"][0], next_am["P"][0], next_am["O5'"][0])
        # Glycosidic chi: O4'-C1'-N9-C4 (purine) or O4'-C1'-N1-C2 (pyrimidine)
        bc = base_codes[i]
        if bc in ("A", "G") and all(a in am for a in ("O4'", "C1'", "N9", "C4")):
            t["chi"] = _dihedral_deg(am["O4'"][0], am["C1'"][0], am["N9"][0], am["C4"][0])
        elif bc in ("C", "U") and all(a in am for a in ("O4'", "C1'", "N1", "C2")):
            t["chi"] = _dihedral_deg(am["O4'"][0], am["C1'"][0], am["N1"][0], am["C2"][0])
        torsions.append(t)

    # 5. Fine-grained bond, angle, and steric clash stats
    bond_errs, ang_errs = [], []
    all_coords, all_res_idx = [], []
    for i, res in enumerate(residues):
        am = res["atoms"]
        rt = res["res_type"]
        for a, b, d0 in BACKBONE_BONDS + BASE_BONDS_BY_RES.get(rt, ()):
            if a in am and b in am:
                bond_errs.append(abs(float(np.linalg.norm(am[a][0] - am[b][0])) - d0))
        if i > 0 and residues[i - 1]["chain"] == res["chain"]:
            pam = residues[i - 1]["atoms"]
            if "O3'" in pam and "P" in am:
                d_op = float(np.linalg.norm(pam["O3'"][0] - am["P"][0]))
                if d_op < 3.5:
                    bond_errs.append(abs(d_op - 1.607))
                    if "C3'" in pam:
                        ang_errs.append(abs(_angle_deg(pam["C3'"][0], pam["O3'"][0], am["P"][0]) - 120.1))
                    if "O5'" in am:
                        ang_errs.append(abs(_angle_deg(pam["O3'"][0], am["P"][0], am["O5'"][0]) - 104.0))
        for a, b, c, ang0 in (
            ("P", "O5'", "C5'", 120.9), ("O5'", "C5'", "C4'", 111.5),
            ("C5'", "C4'", "C3'", 115.8), ("C4'", "C3'", "O3'", 112.5),
        ):
            if a in am and b in am and c in am:
                ang_errs.append(abs(_angle_deg(am[a][0], am[b][0], am[c][0]) - ang0))
        for an, (xyz, _, _) in am.items():
            all_coords.append(xyz)
            all_res_idx.append(i)

    # Non-local steric clash rate (|res_i - res_j| >= 2, heavy atom dist < 2.20 A)
    clash_count = 0
    if len(all_coords) >= 2:
        pts = np.stack(all_coords, axis=0)
        rids = np.array(all_res_idx, dtype=np.int32)
        # Spatial grid/chunk check to stay fast even on large RNAs
        n_a = pts.shape[0]
        chunk = 512
        for s in range(0, n_a, chunk):
            e = min(n_a, s + chunk)
            dmat = np.linalg.norm(pts[s:e, None, :] - pts[None, :, :], axis=-1)
            r_diff = np.abs(rids[s:e, None] - rids[None, :])
            # Upper triangle only (global_row < global_col)
            rows = np.arange(s, e)[:, None]
            cols = np.arange(n_a)[None, :]
            clash_count += int(np.sum((cols > rows) & (r_diff >= 2) & (dmat < 2.20)))

    bond_viol_pct = 100.0 * float(np.mean([e > 0.08 for e in bond_errs])) if bond_errs else 0.0
    ang_viol_pct = 100.0 * float(np.mean([e > 12.0 for e in ang_errs])) if ang_errs else 0.0
    clash_per_100 = 100.0 * float(clash_count) / float(max(1, len(all_coords)))

    return {
        "wc_pairs": wc_pairs,
        "nwc_pairs": nwc_pairs,
        "stacks": stacks,
        "puckers": puckers,
        "torsions": torsions,
        "bond_viol_pct": round(bond_viol_pct, 3),
        "angle_viol_pct": round(ang_viol_pct, 3),
        "clash_per_100": round(clash_per_100, 3),
        "n_atoms": len(all_coords),
        "n_residues": L,
    }


def evaluate_pair_cif(pred_cif: Path, native_cif: Path) -> Dict:
    """Evaluate one predicted mmCIF against its native mmCIF on INF, pucker, torsions, RMSD, and stereo."""
    pred_res = _extract_rna_residues(Path(pred_cif))
    nat_res = _extract_rna_residues(Path(native_cif))
    mapping = _match_residue_lists(pred_res, nat_res)

    # Filter to mutually aligned residues in common index space [0..M-1]
    aligned_pred, aligned_nat = [], []
    for p_i, n_i in enumerate(mapping):
        if n_i is not None:
            aligned_pred.append(pred_res[p_i])
            aligned_nat.append(nat_res[n_i])

    if len(aligned_pred) < 3:
        raise ValueError(f"Too few aligned residues ({len(aligned_pred)}) between {pred_cif} and {native_cif}")

    ann_p = extract_rna_annotations(aligned_pred)
    ann_n = extract_rna_annotations(aligned_nat)

    inf_wc = compute_inf(ann_p["wc_pairs"], ann_n["wc_pairs"])
    inf_nwc = compute_inf(ann_p["nwc_pairs"], ann_n["nwc_pairs"])
    inf_stack = compute_inf(ann_p["stacks"], ann_n["stacks"])
    all_p = {("wc", a, b) for a, b in ann_p["wc_pairs"]} | {("nwc", a, b) for a, b in ann_p["nwc_pairs"]} | {("st", a, b) for a, b in ann_p["stacks"]}
    all_n = {("wc", a, b) for a, b in ann_n["wc_pairs"]} | {("nwc", a, b) for a, b in ann_n["nwc_pairs"]} | {("st", a, b) for a, b in ann_n["stacks"]}
    inf_all = compute_inf(all_p, all_n)

    # Sugar pucker match rate
    p_matches = [
        int(pp == nn)
        for pp, nn in zip(ann_p["puckers"], ann_n["puckers"])
        if pp is not None and nn is not None
    ]
    pucker_acc = float(np.mean(p_matches)) if p_matches else float("nan")

    # Backbone torsion MCQ MAE (deg) across alpha..zeta + chi
    tor_diffs = []
    for tp, tn in zip(ann_p["torsions"], ann_n["torsions"]):
        for k in ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi"):
            if k in tp and k in tn and not (math.isnan(tp[k]) or math.isnan(tn[k])):
                tor_diffs.append(_circ_diff_deg(tp[k], tn[k]))
    mcq_deg = float(np.mean(tor_diffs)) if tor_diffs else float("nan")

    # C3' RMSD and All-Atom RMSD via proper Kabsch
    c3_p, c3_n, aa_p, aa_n = [], [], [], []
    for rp, rn in zip(aligned_pred, aligned_nat):
        amp, amn = rp["atoms"], rn["atoms"]
        if "C3'" in amp and "C3'" in amn:
            c3_p.append(amp["C3'"][0])
            c3_n.append(amn["C3'"][0])
        for an in amp:
            if an in amn:
                aa_p.append(amp[an][0])
                aa_n.append(amn[an][0])

    c3_rmsd = float("nan")
    if len(c3_p) >= 3:
        P, Q = np.stack(c3_p).astype(np.float64), np.stack(c3_n).astype(np.float64)
        _, _, Pa = _kabsch_align_np(P, Q)
        c3_rmsd = float(np.sqrt(np.mean(np.sum((Pa - Q) ** 2, axis=-1))))

    aa_rmsd = float("nan")
    if len(aa_p) >= 3:
        P, Q = np.stack(aa_p).astype(np.float64), np.stack(aa_n).astype(np.float64)
        _, _, Pa = _kabsch_align_np(P, Q)
        aa_rmsd = float(np.sqrt(np.mean(np.sum((Pa - Q) ** 2, axis=-1))))

    return {
        "n_aligned_res": len(aligned_pred),
        "n_ref_wc": len(ann_n["wc_pairs"]),
        "n_ref_nwc": len(ann_n["nwc_pairs"]),
        "n_ref_stack": len(ann_n["stacks"]),
        "inf_wc": round(inf_wc, 5) if not math.isnan(inf_wc) else float("nan"),
        "inf_nwc": round(inf_nwc, 5) if not math.isnan(inf_nwc) else float("nan"),
        "inf_stack": round(inf_stack, 5) if not math.isnan(inf_stack) else float("nan"),
        "inf_all": round(inf_all, 5) if not math.isnan(inf_all) else float("nan"),
        "pucker_acc": round(pucker_acc, 5) if not math.isnan(pucker_acc) else float("nan"),
        "mcq_deg": round(mcq_deg, 3) if not math.isnan(mcq_deg) else float("nan"),
        "c3_rmsd_a": round(c3_rmsd, 4) if not math.isnan(c3_rmsd) else float("nan"),
        "aa_rmsd_a": round(aa_rmsd, 4) if not math.isnan(aa_rmsd) else float("nan"),
        "bond_viol_pct": ann_p["bond_viol_pct"],
        "angle_viol_pct": ann_p["angle_viol_pct"],
        "clash_per_100": ann_p["clash_per_100"],
    }


def _eval_worker(task: Tuple[str, str, str, str]) -> Dict:
    pdb_id, model_name, pred_path, nat_path = task
    res = evaluate_pair_cif(Path(pred_path), Path(nat_path))
    res["pdb_id"] = pdb_id
    res["model"] = model_name
    return res


def evaluate_manifest_models(
    manifest_tsv: Path,
    structures_dir: Path,
    model_specs: Dict[str, str],
    out_tsv: Path,
    out_summary_json: Path,
    workers: int = 16,
) -> Dict:
    """Run parallel INF + backbone + stereo evaluation across models on a manifest (e.g. test_frozen 67)."""
    rows = list(csv.DictReader(manifest_tsv.open(encoding="utf-8"), delimiter="\t"))
    tasks: List[Tuple[str, str, str, str]] = []
    for row in rows:
        pid = row["pdb_id"].upper()
        nat = structures_dir / pid / "native.cif"
        if not nat.is_file():
            continue
        for m_name, spec in model_specs.items():
            # spec can be a filename inside structures_dir/{pid}/ OR a directory containing {pid}.cif
            spec_p = Path(spec)
            if spec_p.is_dir():
                pred = spec_p / f"{pid}.cif"
                if not pred.is_file():
                    pred = spec_p / pid / f"{pid}.cif"
            else:
                pred = structures_dir / pid / spec
            if pred.is_file():
                tasks.append((pid, m_name, str(pred), str(nat)))

    results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_worker, t) for t in tasks]
        for f in as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: (r["model"], r["pdb_id"]))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pdb_id", "model", "n_aligned_res", "n_ref_wc", "n_ref_nwc", "n_ref_stack",
        "inf_wc", "inf_nwc", "inf_stack", "inf_all", "pucker_acc", "mcq_deg",
        "c3_rmsd_a", "aa_rmsd_a", "bond_viol_pct", "angle_viol_pct", "clash_per_100",
    ]
    with out_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(results)

    # Aggregate per-model summary
    summary: Dict[str, Dict] = {}
    metrics = ["inf_wc", "inf_nwc", "inf_stack", "inf_all", "pucker_acc", "mcq_deg", "c3_rmsd_a", "aa_rmsd_a", "bond_viol_pct", "angle_viol_pct", "clash_per_100"]
    for m_name in model_specs.keys():
        sub = [r for r in results if r["model"] == m_name]
        agg: Dict[str, float] = {"n_targets": len(sub)}
        for k in metrics:
            vals = [float(r[k]) for r in sub if not math.isnan(float(r[k]))]
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else float("nan")
            agg[f"{k}_median"] = round(float(np.median(vals)), 4) if vals else float("nan")
        summary[m_name] = agg

    out_summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Self-contained RNA INF & backbone conformation evaluator.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--structures-dir", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="NAME=FILENAME_OR_DIR (repeatable)")
    parser.add_argument("--out-tsv", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    model_specs = {}
    for item in args.model:
        name, spec = item.split("=", 1)
        model_specs[name.strip()] = spec.strip()

    summary = evaluate_manifest_models(
        args.manifest, args.structures_dir, model_specs, args.out_tsv, args.out_summary, workers=args.workers
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
