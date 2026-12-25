#!/usr/bin/env python3
"""Unified OST 2.8.0 + multi-chain joint All-atom/C4'/P RMSD + stereochemistry evaluator for external benchmarks.

Handles FoldBench 15 (multi-chain safe per 12-18 Audit Item 11!), RNA-Puzzles, and CASP15/16-RNA.
Must be run with an OpenStructure 2.8.0 Python interpreter (e.g., `$OST_PYTHON`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _kabsch_rmsd_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.shape != b.shape:
        return float("nan")
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1.0
    return float(np.linalg.norm(a @ u @ vt - b) / np.sqrt(len(a)))


def _score_one_external(task: Tuple[str, str, str, str]) -> Dict:
    tid, method_name, pred_cif_s, nat_cif_s = task
    from ost import io
    from ost.mol.alg import scoring

    info: Dict = {
        "pid": tid,
        "method": method_name,
        "model_cif": pred_cif_s,
        "native_cif": nat_cif_s,
        "error": "",
    }
    try:
        p_path = Path(pred_cif_s)
        n_path = Path(nat_cif_s)
        info["model_sha"] = hashlib.sha256(p_path.read_bytes()).hexdigest()
        info["native_sha"] = hashlib.sha256(n_path.read_bytes()).hexdigest()

        model = io.LoadMMCIF(str(p_path), fault_tolerant=True)
        native = io.LoadMMCIF(str(n_path), fault_tolerant=True)

        # Standard OST 2.8.0 multi-chain scoring (stereochecks ON & OFF)
        s = scoring.Scorer(model, native, min_pep_length=4, min_nuc_length=4)
        s_ns = scoring.Scorer(model, native, min_pep_length=4, min_nuc_length=4, lddt_no_stereochecks=True)

        # Joint multi-chain all-atom / C4' / P Kabsch RMSD using OST rigid_mapping (per 12-18 Audit Item 11!)
        x_aa, y_aa = [], []
        x_c4, y_c4 = [], []
        x_p, y_p = [], []
        n_mapped_res = 0
        for (nat_ch, mod_ch), aln in s.rigid_mapping.alns.items():
            for col in aln:
                if col[0] == "-" or col[1] == "-":
                    continue
                r_nat = col.GetResidue(0)
                r_mod = col.GetResidue(1)
                if not r_nat.IsValid() or not r_mod.IsValid():
                    continue
                n_mapped_res += 1
                nat_atoms = {a.name: np.array([a.pos[0], a.pos[1], a.pos[2]], dtype=np.float64)
                             for a in r_nat.atoms if a.element not in ("H", "D")}
                mod_atoms = {a.name: np.array([a.pos[0], a.pos[1], a.pos[2]], dtype=np.float64)
                             for a in r_mod.atoms if a.element not in ("H", "D")}
                for an in sorted(set(nat_atoms) & set(mod_atoms)):
                    x_aa.append(mod_atoms[an])
                    y_aa.append(nat_atoms[an])
                    if an == "C4'":
                        x_c4.append(mod_atoms[an])
                        y_c4.append(nat_atoms[an])
                    elif an == "P":
                        x_p.append(mod_atoms[an])
                        y_p.append(nat_atoms[an])

        aa_rmsd = _kabsch_rmsd_np(np.array(x_aa), np.array(y_aa)) if len(x_aa) >= 3 else float("nan")
        c4_rmsd = _kabsch_rmsd_np(np.array(x_c4), np.array(y_c4)) if len(x_c4) >= 3 else float("nan")
        p_rmsd = _kabsch_rmsd_np(np.array(x_p), np.array(y_p)) if len(x_p) >= 3 else float("nan")

        n_cl = len(s.model_clashes) if s.model_clashes is not None else -1
        n_bd = len(s.model_bad_bonds) if s.model_bad_bonds is not None else -1
        n_an = len(s.model_bad_angles) if s.model_bad_angles is not None else -1
        any_v = int((n_cl > 0) or (n_bd > 0) or (n_an > 0))

        info.update({
            "lddt": float(s.lddt),
            "lddt_no_stereo": float(s_ns.lddt),
            "stereo_penalty": float(s_ns.lddt - s.lddt),
            "tm_score": float(s.tm_score),
            "gdt_ts": float(s.gdtts),
            "c3_rmsd": float(s.rmsd),
            "c4_rmsd": c4_rmsd,
            "p_rmsd": p_rmsd,
            "all_atom_rmsd": aa_rmsd,
            "mapped_res": n_mapped_res,
            "matched_heavy_atoms": len(x_aa),
            "model_clashes": n_cl,
            "model_bad_bonds": n_bd,
            "model_bad_angles": n_an,
            "has_any_violation": any_v,
        })
    except Exception:
        info["error"] = traceback.format_exc()[-600:].replace("\n", " | ")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Audited OST 2.8.0 evaluator for external RNA benchmarks.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--method-name", type=str, required=True)
    parser.add_argument("--output-tsv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8"), delimiter="\t"))
    id_col = "target_id" if "target_id" in rows[0] else "pdb_id"
    tasks = []
    for row in rows:
        tid = row[id_col].upper()
        p = args.pred_dir / f"{tid}.cif"
        if not p.is_file():
            p = args.pred_dir / f"{tid.lower()}.cif"
        n = args.native_dir / f"{tid}.cif"
        if not n.is_file():
            n = args.native_dir / f"{tid.lower()}.cif"
        tasks.append((tid, args.method_name, str(p), str(n)))

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(_score_one_external, t) for t in tasks]):
            results.append(fut.result())

    results.sort(key=lambda r: r["pid"])
    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pid", "method", "lddt", "lddt_no_stereo", "stereo_penalty",
        "tm_score", "gdt_ts", "c3_rmsd", "c4_rmsd", "p_rmsd", "all_atom_rmsd",
        "mapped_res", "matched_heavy_atoms",
        "model_clashes", "model_bad_bonds", "model_bad_angles", "has_any_violation",
        "model_sha", "native_sha", "error",
    ]
    with args.output_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    ok = [r for r in results if not r.get("error")]
    def _mean(k):
        v = [float(r[k]) for r in ok if r.get(k) not in (None, "") and math.isfinite(float(r[k]))]
        return round(float(np.mean(v)), 6) if v else float("nan")
    def _nz(k):
        return sum(1 for r in ok if int(r.get(k, 0)) > 0)

    summary = {
        "method": args.method_name,
        "n_total": len(results),
        "n_scored": len(ok),
        "n_errors": len(results) - len(ok),
        "lddt_mean": _mean("lddt"),
        "lddt_no_stereo_mean": _mean("lddt_no_stereo"),
        "tm_score_mean": _mean("tm_score"),
        "gdt_ts_mean": _mean("gdt_ts"),
        "c3_rmsd_mean": _mean("c3_rmsd"),
        "c4_rmsd_mean": _mean("c4_rmsd"),
        "p_rmsd_mean": _mean("p_rmsd"),
        "all_atom_rmsd_mean": _mean("all_atom_rmsd"),
        "viol_any_targets": _nz("has_any_violation"),
        "viol_clashes_nz_targets": _nz("model_clashes"),
        "viol_bad_bonds_nz_targets": _nz("model_bad_bonds"),
        "viol_bad_angles_nz_targets": _nz("model_bad_angles"),
    }
    args.output_tsv.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.method_name}] External scored {len(ok)}/{len(results)} | lDDT={summary['lddt_mean']:.4f} | C3={summary['c3_rmsd_mean']:.4f} | AA={summary['all_atom_rmsd_mean']:.4f} | viol={summary['viol_any_targets']}/{len(ok)}", flush=True)


if __name__ == "__main__":
    main()
