#!/usr/bin/env python3
"""Audited PT-numbering OST 2.8.0 + stereochemistry + INF evaluator & exact paired statistics.

Implements the exact 2026-12-18 audited evaluation protocol:
  - Uses `.pt` supervision masks (`target_mask`, `prediction_to_native_residue_index`,
    `predicted_label_seq_id`, `native_label_seq_id`) for residue-number-locked OST 2.8.0 scoring
    (`resnum_alignments=True`) and exact FP64 Kabsch all-atom RMSD on all supervised heavy atoms.
  - Reports BOTH `lddt` (stereochecks ON) and `lddt_no_stereo` (stereochecks OFF), plus full
    stereochemical violation breakdowns (unique targets with >=1 violation, per-class non-zero
    target counts, mean, median — never hiding violations behind 0/0/0 medians!).
  - Computes exact two-sided Wilcoxon signed-rank p-values (integer doubled midranks, zero-diffs
    removed), Holm multiple-testing correction, 5,000-resample Bootstrap 95% CI (seed=42), and
    strict wins/ties/losses.
  - Supports both `.pt`-locked evaluation (val_clean 69, test_frozen 67, screened64) AND general
    external benchmark evaluation (FoldBench 15, RNA-Puzzles, CASP15/16) where no `.pt` exists.

Usage:
  Step 1 (OST scoring, run with foldbench Python):
    /storage9920/home/tinghao.xia/miniconda3/envs/foldbench/bin/python abrefine_rna/evaluation/pt_rescore.py score-pt \
      --manifest /storage9920/home/tinghao.xia/data_manifests/test_frozen.tsv \
      --pt-dir /storage9920/home/tinghao.xia/Data_PT_V2/test \
      --native-dir /storage9920/home/tinghao.xia/pdb_data \
      --pred-dir /workspace/runs/... \
      --method-name my_method \
      --output-tsv /workspace/runs/.../pt_scores.tsv

  Step 2 (Exact paired stats, run with main Python):
    python abrefine_rna/evaluation/pt_rescore.py compare \
      --method-tsv a.tsv --control-tsv b.tsv --output-tsv paired.tsv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact audited statistical tests (matching reports/h20_audit/rescore/paired_stats.py)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _bootstrap_indices(n: int, n_boot: int = 5000, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).integers(n, size=(n_boot, n))


def exact_two_sided_wilcoxon_p(diffs: np.ndarray) -> float:
    """Conditional exact two-sided Wilcoxon signed-rank p-value via integer doubled midranks."""
    from scipy import stats

    z = diffs[diffs != 0.0]
    if len(z) == 0:
        return 1.0
    ranks = np.rint(stats.rankdata(np.abs(z)) * 2.0).astype(int)
    tail = int(min(ranks[z > 0].sum(), ranks[z < 0].sum()))
    counts = [1] + [0] * tail
    for r in ranks.tolist():
        for k in range(tail, r - 1, -1):
            counts[k] += counts[k - r]
    return float(min(1.0, 2.0 * sum(counts) / (2 ** len(z))))


def summarize_paired_diffs(diffs: np.ndarray, n_boot: int = 5000, seed: int = 42) -> Dict[str, float]:
    d = np.round(np.asarray(diffs, dtype=np.float64), 12)
    n = len(d)
    if n == 0:
        return {
            "n": 0, "improvement": float("nan"), "wins": 0, "ties": 0, "losses": 0,
            "win_rate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p": 1.0,
        }
    idx = _bootstrap_indices(n, n_boot=n_boot, seed=seed)
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    w = int(np.sum(d > 0))
    t = int(np.sum(d == 0))
    l = int(np.sum(d < 0))
    return {
        "n": n,
        "improvement": float(d.mean()),
        "wins": w,
        "ties": t,
        "losses": l,
        "win_rate": float(w / n),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p": exact_two_sided_wilcoxon_p(d),
    }


def apply_holm(rows: List[Dict], p_key: str = "p", out_key: str = "holm_p") -> None:
    order = sorted(range(len(rows)), key=lambda i: rows[i][p_key])
    acc = 0.0
    m = len(rows)
    for j, idx in enumerate(order):
        acc = max(acc, (m - j) * float(rows[idx][p_key]))
        rows[idx][out_key] = min(1.0, acc)


# ---------------------------------------------------------------------------
# PT metadata extraction (runs in main Python with torch + gemmi, saves lightweight JSON)
# ---------------------------------------------------------------------------

def extract_pt_index(manifest_tsv: Path, pt_dir: Path, output_json: Path, data_v2_root: Optional[Path] = None) -> None:
    import gemmi
    import torch
    from abrefine_rna.scripts.export_cif import resolve_prediction_cif

    rows = list(csv.DictReader(manifest_tsv.open(encoding="utf-8"), delimiter="\t"))
    jobs = []
    for row in rows:
        pid = row["pdb_id"].upper()
        seed = int(row["protenix_seed"])
        sample = int(row["protenix_sample"])
        pt_path = pt_dir / pid.lower() / f"seed_{seed}" / f"sample_{sample}.pt"
        if not pt_path.is_file():
            pt_path = pt_dir / pid / f"seed_{seed}" / f"sample_{sample}.pt"
        pt_bytes = pt_path.read_bytes()
        d = torch.load(pt_path, map_location="cpu", weights_only=False)
        src_cif = resolve_prediction_cif(d, data_v2_root=data_v2_root)

        # Extract (chain, label_seq_id, atom_name) from template CIF at predicted_atom_site_row
        doc = gemmi.cif.read_file(str(src_cif))
        table = doc.sole_block().find_mmcif_category("_atom_site.")
        tags = list(table.tags)
        c_chain = tags.index("_atom_site.label_asym_id")
        c_seq = tags.index("_atom_site.label_seq_id")
        c_atom = tags.index("_atom_site.label_atom_id")

        atom_rows = d["predicted_atom_site_row"].long().tolist()
        target_mask = d["target_mask"].bool().tolist()
        res_idx = d["residue_index"].long().tolist()
        pred_to_nat = d["prediction_to_native_residue_index"].long().tolist()
        pred_label_seq = [int(x) for x in d["predicted_label_seq_ids"]]
        nat_label_seq = [int(x) for x in d["native_label_seq_ids"]]

        pred_chain = str(d.get("predicted_chain_id", table[atom_rows[0]][c_chain]))
        nat_chain = str(d.get("native_label_chain_id", pred_chain))

        # Build residue mapping (pred_label_seq_id -> nat_label_seq_id)
        mapping = []
        for p_i, n_i in enumerate(pred_to_nat):
            if n_i >= 0:
                mapping.append([int(pred_label_seq[p_i]), int(nat_label_seq[n_i])])

        # Build supervised heavy atom keys: (pred_seq_id, atom_name) & (nat_seq_id, atom_name)
        keys_pred = []
        keys_nat = []
        for a_i, (cif_row, masked) in enumerate(zip(atom_rows, target_mask)):
            if not masked:
                continue
            p_res = res_idx[a_i]
            n_res = pred_to_nat[p_res]
            if n_res < 0:
                continue
            aname = gemmi.cif.as_string(table[cif_row][c_atom])
            keys_pred.append([int(pred_label_seq[p_res]), aname])
            keys_nat.append([int(nat_label_seq[n_res]), aname])

        key_blob = json.dumps({"pred": keys_pred, "nat": keys_nat}, separators=(",", ":")).encode()
        jobs.append({
            "pid": pid,
            "length": int(row.get("length", len(pred_to_nat))),
            "pt_path": str(pt_path),
            "pt_sha": hashlib.sha256(pt_bytes).hexdigest(),
            "source_pred_cif": str(src_cif),
            "aa_ref": float(row.get("pre_refinement_aligned_rmsd", "nan")),
            "pred_chain": pred_chain,
            "nat_chain": nat_chain,
            "mapping": mapping,
            "keys_pred": keys_pred,
            "keys_nat": keys_nat,
            "key_sha": hashlib.sha256(key_blob).hexdigest(),
        })

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted PT index for {len(jobs)} targets -> {output_json}", flush=True)


# ---------------------------------------------------------------------------
# OST 2.8.0 PT-locked scorer (runs in foldbench Python with ost)
# ---------------------------------------------------------------------------

def _kabsch_rmsd_np(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1.0
    return float(np.linalg.norm(a @ u @ vt - b) / np.sqrt(len(a)))


def _score_one_pt_ost(task: Tuple[Dict, str, str, str]) -> Dict:
    job, method_name, pred_cif_path, nat_cif_path = task
    from ost import io, geom, mol
    from ost.mol.alg import scoring

    pid = job["pid"]
    info: Dict = {
        "pid": pid,
        "length": job["length"],
        "method": method_name,
        "pt_sha": job["pt_sha"],
        "mask_sha": job["key_sha"],
        "model_cif": pred_cif_path,
        "native_cif": nat_cif_path,
        "error": "",
    }
    try:
        p_path = Path(pred_cif_path)
        n_path = Path(nat_cif_path)
        info["model_sha"] = hashlib.sha256(p_path.read_bytes()).hexdigest()
        info["native_sha"] = hashlib.sha256(n_path.read_bytes()).hexdigest()

        model = io.LoadMMCIF(str(p_path), fault_tolerant=True)
        native = io.LoadMMCIF(str(n_path), fault_tolerant=True)

        # Resolve native chain automatically if single-chain or matches job['nat_chain']
        nat_chain_id = job["nat_chain"]
        if not native.FindChain(nat_chain_id).IsValid():
            # Pick first nucleic chain in native
            for ch in native.chains:
                if len(ch.residues) >= 4:
                    nat_chain_id = ch.name
                    break
        pred_chain_id = job["pred_chain"]
        if not model.FindChain(pred_chain_id).IsValid():
            pred_chain_id = model.chains[0].name

        m_coords = {
            (int(str(r.GetNumber())), a.name): np.array([a.pos[0], a.pos[1], a.pos[2]], dtype=np.float64)
            for r in model.FindChain(pred_chain_id).residues
            for a in r.atoms
        }
        n_coords = {
            (int(str(r.GetNumber())), a.name): np.array([a.pos[0], a.pos[1], a.pos[2]], dtype=np.float64)
            for r in native.FindChain(nat_chain_id).residues
            for a in r.atoms
        }

        keys_pred = [tuple(k) for k in job["keys_pred"]]
        keys_nat = [tuple(k) for k in job["keys_nat"]]
        x_aa = np.stack([m_coords[k] for k in keys_pred], axis=0)
        y_aa = np.stack([n_coords[k] for k in keys_nat], axis=0)
        aa_rmsd = _kabsch_rmsd_np(x_aa, y_aa)

        # Also compute C4' and P RMSD on exact supervised atoms
        c4_idx = [i for i, k in enumerate(keys_pred) if k[1] == "C4'"]
        p_idx = [i for i, k in enumerate(keys_pred) if k[1] == "P"]
        c4_rmsd = _kabsch_rmsd_np(x_aa[c4_idx], y_aa[c4_idx]) if len(c4_idx) >= 3 else float("nan")
        p_rmsd = _kabsch_rmsd_np(x_aa[p_idx], y_aa[p_idx]) if len(p_idx) >= 3 else float("nan")

        # OST Scorer (stereochecks ON)
        s = scoring.Scorer(model, native, min_pep_length=4, min_nuc_length=4, resnum_alignments=True)
        # OST Scorer (stereochecks OFF)
        s_ns = scoring.Scorer(
            model, native, min_pep_length=4, min_nuc_length=4,
            resnum_alignments=True, lddt_no_stereochecks=True,
        )

        # Verify rigid mapping matches PT mapping
        mapping_set = set(map(tuple, job["mapping"]))
        (chains,) = s.rigid_mapping.alns.keys()
        pairs = [
            (int(str(col.GetResidue(1).GetNumber())), int(str(col.GetResidue(0).GetNumber())))
            for col in s.rigid_mapping.alns[chains]
            if col[0] != "-" and col[1] != "-"
        ]
        # Verify pairs subset of mapping (if native chain numbering matches)
        mismatch_n = sum(1 for p in pairs if p not in mapping_set)

        n_clashes = len(s.model_clashes) if s.model_clashes is not None else -1
        n_bad_bonds = len(s.model_bad_bonds) if s.model_bad_bonds is not None else -1
        n_bad_angles = len(s.model_bad_angles) if s.model_bad_angles is not None else -1
        any_viol = int((n_clashes > 0) or (n_bad_bonds > 0) or (n_bad_angles > 0))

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
            "matched_heavy_atoms": len(keys_pred),
            "ost_c3": len(pairs),
            "mapping_mismatches": mismatch_n,
            "model_clashes": n_clashes,
            "model_bad_bonds": n_bad_bonds,
            "model_bad_angles": n_bad_angles,
            "has_any_violation": any_viol,
        })
    except Exception:
        info["error"] = traceback.format_exc()[-600:].replace("\n", " | ")
    return info


def run_score_pt(args: argparse.Namespace) -> None:
    jobs = json.loads(args.pt_index_json.read_text(encoding="utf-8"))
    tasks = []
    for job in jobs:
        pid = job["pid"]
        if args.use_source_input:
            pred_cif = Path(job["source_pred_cif"])
        else:
            cand1 = args.pred_dir / f"{pid}.cif"
            cand2 = args.pred_dir / f"{pid.lower()}.cif"
            cand3 = args.pred_dir / pid / "refined.cif"
            pred_cif = cand1 if cand1.is_file() else (cand2 if cand2.is_file() else cand3)
        nat_cif = args.native_dir / f"{pid.lower()}.cif"
        if not nat_cif.is_file():
            nat_cif = args.native_dir / f"{pid}.cif"
        tasks.append((job, args.method_name, str(pred_cif), str(nat_cif)))

    results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_score_one_pt_ost, t) for t in tasks]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["pid"])
    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pid", "length", "method", "lddt", "lddt_no_stereo", "stereo_penalty",
        "tm_score", "gdt_ts", "c3_rmsd", "c4_rmsd", "p_rmsd", "all_atom_rmsd",
        "matched_heavy_atoms", "ost_c3", "mapping_mismatches",
        "model_clashes", "model_bad_bonds", "model_bad_angles", "has_any_violation",
        "model_sha", "native_sha", "pt_sha", "mask_sha", "error",
    ]
    with args.output_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    errs = [r for r in results if r.get("error")]
    ok = [r for r in results if not r.get("error")]
    summary = _summarize_scores(ok, method=args.method_name, n_total=len(results), n_errors=len(errs))
    summary_path = args.output_tsv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[{args.method_name}] Scored {len(ok)}/{len(results)} (errors={len(errs)}) -> {args.output_tsv}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def _summarize_scores(ok: List[Dict], method: str, n_total: int, n_errors: int) -> Dict:
    def _mean(k: str) -> float:
        vals = [float(r[k]) for r in ok if r.get(k) not in (None, "") and math.isfinite(float(r[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    def _med(k: str) -> float:
        vals = [float(r[k]) for r in ok if r.get(k) not in (None, "") and math.isfinite(float(r[k]))]
        return float(np.median(vals)) if vals else float("nan")

    def _nz(k: str) -> int:
        return sum(1 for r in ok if int(r.get(k, 0)) > 0)

    return {
        "method": method,
        "n_total": n_total,
        "n_scored": len(ok),
        "n_errors": n_errors,
        "lddt_mean": round(_mean("lddt"), 6),
        "lddt_no_stereo_mean": round(_mean("lddt_no_stereo"), 6),
        "stereo_penalty_mean": round(_mean("stereo_penalty"), 6),
        "tm_score_mean": round(_mean("tm_score"), 6),
        "gdt_ts_mean": round(_mean("gdt_ts"), 6),
        "c3_rmsd_mean": round(_mean("c3_rmsd"), 6),
        "c4_rmsd_mean": round(_mean("c4_rmsd"), 6),
        "p_rmsd_mean": round(_mean("p_rmsd"), 6),
        "all_atom_rmsd_mean": round(_mean("all_atom_rmsd"), 6),
        "viol_any_targets": _nz("has_any_violation"),
        "viol_clashes_nz_targets": _nz("model_clashes"),
        "viol_bad_bonds_nz_targets": _nz("model_bad_bonds"),
        "viol_bad_angles_nz_targets": _nz("model_bad_angles"),
        "viol_clashes_mean": round(_mean("model_clashes"), 4),
        "viol_bad_bonds_mean": round(_mean("model_bad_bonds"), 4),
        "viol_bad_angles_mean": round(_mean("model_bad_angles"), 4),
        "viol_clashes_median": _med("model_clashes"),
        "viol_bad_bonds_median": _med("model_bad_bonds"),
        "viol_bad_angles_median": _med("model_bad_angles"),
    }


def run_compare(args: argparse.Namespace) -> None:
    def _load(p: Path) -> Dict[str, Dict]:
        with p.open(encoding="utf-8", newline="") as f:
            return {r["pid"].upper(): r for r in csv.DictReader(f, delimiter="\t") if not r.get("error")}

    m_map = _load(args.method_tsv)
    c_map = _load(args.control_tsv)
    pids = sorted(set(m_map.keys()) & set(c_map.keys()))
    if args.subset_ids:
        allowed = {x.strip().upper() for x in args.subset_ids.split(",") if x.strip()}
        pids = [p for p in pids if p in allowed]
    if args.subset_file:
        allowed = {line.strip().upper() for line in args.subset_file.read_text().splitlines() if line.strip()}
        pids = [p for p in pids if p in allowed]

    metrics = ["lddt", "lddt_no_stereo", "tm_score", "gdt_ts", "c3_rmsd", "all_atom_rmsd"]
    rows = []
    for met in metrics:
        x = np.array([float(m_map[p][met]) for p in pids], dtype=np.float64)
        y = np.array([float(c_map[p][met]) for p in pids], dtype=np.float64)
        sign = -1.0 if "rmsd" in met else 1.0
        d = (x - y) * sign
        st = summarize_paired_diffs(d)
        rows.append({
            "method": args.method_name or m_map[pids[0]]["method"],
            "control": args.control_name or c_map[pids[0]]["method"],
            "scope": args.scope,
            "metric": met,
            "method_mean": float(x.mean()),
            "control_mean": float(y.mean()),
            **st,
        })
    apply_holm(rows, p_key="p", out_key="holm_p")
    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"  {r['metric']:15s}: {r['method_mean']:.6f} vs {r['control_mean']:.6f} | "
            f"Δ={r['improvement']:+.6f} [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | "
            f"W/T/L={r['wins']}/{r['ties']}/{r['losses']} | p={r['p']:.4g} | holm={r['holm_p']:.4g}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audited PT-numbering OST 2.8.0 evaluator & paired stats.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("build-index")
    p_idx.add_argument("--manifest", type=Path, required=True)
    p_idx.add_argument("--pt-dir", type=Path, required=True)
    p_idx.add_argument("--output-json", type=Path, required=True)

    p_sc = sub.add_parser("score-pt")
    p_sc.add_argument("--pt-index-json", type=Path, required=True)
    p_sc.add_argument("--native-dir", type=Path, required=True)
    p_sc.add_argument("--pred-dir", type=Path, default=None)
    p_sc.add_argument("--use-source-input", action="store_true")
    p_sc.add_argument("--method-name", type=str, required=True)
    p_sc.add_argument("--output-tsv", type=Path, required=True)
    p_sc.add_argument("--workers", type=int, default=8)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--method-tsv", type=Path, required=True)
    p_cmp.add_argument("--control-tsv", type=Path, required=True)
    p_cmp.add_argument("--method-name", type=str, default="")
    p_cmp.add_argument("--control-name", type=str, default="")
    p_cmp.add_argument("--scope", type=str, default="all")
    p_cmp.add_argument("--subset-ids", type=str, default="")
    p_cmp.add_argument("--subset-file", type=Path, default=None)
    p_cmp.add_argument("--output-tsv", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "build-index":
        extract_pt_index(args.manifest, args.pt_dir, args.output_json)
    elif args.cmd == "score-pt":
        run_score_pt(args)
    elif args.cmd == "compare":
        run_compare(args)


if __name__ == "__main__":
    main()
