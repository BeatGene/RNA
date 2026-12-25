#!/usr/bin/env python3
"""Runner for official RNArefine (Tsukiyama et al., bioRxiv 2026, Zhang Lab) standalone baseline.

Two-stage official pipeline per RNA mmCIF:
  1. Geometric-attention base-pair & base-stacking restraint prediction (`RNArefinebp/main.py` on GPU/CPU).
  2. Full-atom Monte Carlo + L-BFGS physical refinement (`RNArefine -m 3 -mtime ... -ltime ...`) in parallel on CPU.
  3. Maps refined heavy-atom coordinates (`rnaref3d.pdb`) back onto original mmCIF preserving metadata.
  4. Transparently logs exact `status`, `bp_sec`, `refine_sec`, `elapsed_sec` (TRUE wall-clock even on failure),
     `drift_rmsd_a`, and `out_sha256`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from abrefine_rna.scripts.run_qrnas_baseline import _apply_qrnas_pdb_to_cif, _cif_to_qrnas_pdb


def _run_bp_stage(
    pid: str,
    in_cif: Path,
    work_dir: Path,
    rnarefine_root: Path,
    timeout_sec: int,
) -> Dict:
    """Export clean PDB and run RNArefinebp/main.py on GPU."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    in_pdb = work_dir / f"{pid}.pdb"
    atom_keys = _cif_to_qrnas_pdb(in_cif, in_pdb)
    chains = sorted({c for c, _, _, _ in atom_keys})
    n_res = len({(c, r) for c, r, _, _ in atom_keys})
    if len(chains) != 1:
        return {
            "pdb_id": pid, "n_res": n_res, "n_chains": len(chains),
            "bp_ok": False, "bp_sec": round(time.perf_counter() - t0, 3),
            "bp_err": f"skipped_multichain:{len(chains)}",
            "in_pdb": str(in_pdb),
        }

    cmd = ["python", str(rnarefine_root / "RNArefinebp/main.py"), "--pdb", str(in_pdb), "-o", str(work_dir)]
    try:
        proc = subprocess.run(
            cmd, cwd=str(rnarefine_root), capture_output=True, text=True, timeout=timeout_sec
        )
        bp_sec = round(time.perf_counter() - t0, 3)
        bp_file = work_dir / "RNArefine_bp.txt"
        st_file = work_dir / "RNArefine_stack.txt"
        if proc.returncode != 0 or not bp_file.is_file() or not st_file.is_file():
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().replace("\n", " ")[-200:]
            return {
                "pdb_id": pid, "n_res": n_res, "n_chains": 1,
                "bp_ok": False, "bp_sec": bp_sec, "bp_err": f"bp_fail:{err}",
                "in_pdb": str(in_pdb),
            }
        return {
            "pdb_id": pid, "n_res": n_res, "n_chains": 1,
            "bp_ok": True, "bp_sec": bp_sec, "bp_err": "",
            "in_pdb": str(in_pdb), "bp_file": str(bp_file), "st_file": str(st_file),
        }
    except subprocess.TimeoutExpired:
        return {
            "pdb_id": pid, "n_res": n_res, "n_chains": 1,
            "bp_ok": False, "bp_sec": round(time.perf_counter() - t0, 3),
            "bp_err": f"bp_timeout:{timeout_sec}s", "in_pdb": str(in_pdb),
        }
    except Exception as exc:
        return {
            "pdb_id": pid, "n_res": n_res, "n_chains": 1,
            "bp_ok": False, "bp_sec": round(time.perf_counter() - t0, 3),
            "bp_err": f"bp_exc:{type(exc).__name__}:{str(exc)[:140]}", "in_pdb": str(in_pdb),
        }


def _run_refine_stage(task: Tuple[Dict, str, str, str, str, int, int, int, int]) -> Dict:
    bp_rec, in_cif_s, out_cif_s, work_dir_s, rnarefine_root_s, mode, mtime, ltime, timeout_sec = task
    pid = bp_rec["pdb_id"]
    in_cif = Path(in_cif_s)
    out_cif = Path(out_cif_s)
    work_dir = Path(work_dir_s)
    rnarefine_root = Path(rnarefine_root_s)
    out_cif.parent.mkdir(parents=True, exist_ok=True)

    if not bp_rec["bp_ok"]:
        shutil.copy2(in_cif, out_cif)
        return {
            "pdb_id": pid,
            "n_res": bp_rec["n_res"],
            "n_chains": bp_rec["n_chains"],
            "status": bp_rec["bp_err"],
            "bp_sec": bp_rec["bp_sec"],
            "refine_sec": 0.0,
            "elapsed_sec": bp_rec["bp_sec"],
            "drift_rmsd_a": 0.0,
            "matched_atoms": 0,
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        }

    t0 = time.perf_counter()
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    bin_path = rnarefine_root / ".local/bin/RNArefine"
    cmd = [
        str(bin_path),
        "-i", bp_rec["in_pdb"],
        "-o", str(work_dir),
        "-bp", bp_rec["bp_file"],
        "-st", bp_rec["st_file"],
        "-m", str(mode),
        "-mtime", str(mtime),
        "-ltime", str(ltime),
    ]
    try:
        proc = subprocess.run(cmd, cwd=str(rnarefine_root), env=env, capture_output=True, text=True, timeout=timeout_sec)
        ref_sec = round(time.perf_counter() - t0, 3)
        out_pdb = work_dir / "rnaref3d.pdb"
        if proc.returncode != 0 or not out_pdb.is_file() or out_pdb.stat().st_size < 100:
            shutil.copy2(in_cif, out_cif)
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().replace("\n", " ")[-180:]
            return {
                "pdb_id": pid, "n_res": bp_rec["n_res"], "n_chains": 1,
                "status": f"refine_fail:{err}",
                "bp_sec": bp_rec["bp_sec"], "refine_sec": ref_sec,
                "elapsed_sec": round(bp_rec["bp_sec"] + ref_sec, 3),
                "drift_rmsd_a": 0.0, "matched_atoms": 0,
                "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
            }
        stats = _apply_qrnas_pdb_to_cif(in_cif, out_pdb, out_cif)
        return {
            "pdb_id": pid, "n_res": bp_rec["n_res"], "n_chains": 1,
            "status": "ok",
            "bp_sec": bp_rec["bp_sec"], "refine_sec": ref_sec,
            "elapsed_sec": round(bp_rec["bp_sec"] + ref_sec, 3),
            "drift_rmsd_a": round(float(stats.get("mean_disp_a", 0.0)), 4),
            "matched_atoms": int(stats.get("matched_atoms", 0)),
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        }
    except subprocess.TimeoutExpired:
        ref_sec = round(time.perf_counter() - t0, 3)
        out_pdb = work_dir / "rnaref3d.pdb"
        if out_pdb.is_file() and out_pdb.stat().st_size > 100:
            stats = _apply_qrnas_pdb_to_cif(in_cif, out_pdb, out_cif)
            st_lbl = f"timeout_partial:{timeout_sec}s"
            drift = round(float(stats.get("mean_disp_a", 0.0)), 4)
            matched = int(stats.get("matched_atoms", 0))
        else:
            shutil.copy2(in_cif, out_cif)
            st_lbl = f"timeout_fallback:{timeout_sec}s"
            drift, matched = 0.0, 0
        return {
            "pdb_id": pid, "n_res": bp_rec["n_res"], "n_chains": 1,
            "status": st_lbl,
            "bp_sec": bp_rec["bp_sec"], "refine_sec": ref_sec,
            "elapsed_sec": round(bp_rec["bp_sec"] + ref_sec, 3),
            "drift_rmsd_a": drift, "matched_atoms": matched,
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        }
    except Exception as exc:
        ref_sec = round(time.perf_counter() - t0, 3)
        shutil.copy2(in_cif, out_cif)
        return {
            "pdb_id": pid, "n_res": bp_rec["n_res"], "n_chains": 1,
            "status": f"refine_exc:{type(exc).__name__}:{str(exc)[:140]}",
            "bp_sec": bp_rec["bp_sec"], "refine_sec": ref_sec,
            "elapsed_sec": round(bp_rec["bp_sec"] + ref_sec, 3),
            "drift_rmsd_a": 0.0, "matched_atoms": 0,
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RNArefine (2026 Zhang Lab) baseline on RNA mmCIFs.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--rnarefine-root", type=Path, default=Path("/workspace/runs/tools/RNArefine"))
    parser.add_argument("--mode", type=int, default=3)
    parser.add_argument("--mtime", type=int, default=300)
    parser.add_argument("--ltime", type=int, default=120)
    parser.add_argument("--bp-timeout", type=int, default=240)
    parser.add_argument("--refine-timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_root = args.output_dir / "_work"
    work_root.mkdir(parents=True, exist_ok=True)

    allowed = None
    if args.manifest is not None:
        with args.manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
            col = "target_id" if "target_id" in rows[0] else "pdb_id"
            allowed = {r[col].upper() for r in rows}

    cifs = []
    for cif in sorted(args.input_dir.glob("*.cif")):
        pid = cif.stem.upper()
        if allowed is not None and pid not in allowed:
            continue
        cifs.append((pid, cif))

    print(f"[RNArefine] Stage 1: BP/Stacking prediction for {len(cifs)} targets...", flush=True)
    bp_recs = []
    for pid, cif in cifs:
        r = _run_bp_stage(pid, cif, work_root / pid, args.rnarefine_root, args.bp_timeout)
        bp_recs.append((r, cif))
        print(f"  [BP] {pid:14s}: ok={r['bp_ok']} ({r['bp_sec']}s) {r['bp_err'][:60]}", flush=True)

    print(f"[RNArefine] Stage 2: MC+L-BFGS refinement (mode={args.mode}, mtime={args.mtime}s, ltime={args.ltime}s, workers={args.workers})...", flush=True)
    tasks = [
        (r, str(cif), str(args.output_dir / f"{r['pdb_id']}.cif"), str(work_root / r["pdb_id"]),
         str(args.rnarefine_root), args.mode, args.mtime, args.ltime, args.refine_timeout)
        for r, cif in bp_recs
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(_run_refine_stage, t) for t in tasks]):
            res = fut.result()
            results.append(res)
            print(f"  [REF] {res['pdb_id']:14s}: {res['status'][:40]:40s} | drift={res['drift_rmsd_a']:.4f}A | {res['elapsed_sec']:.1f}s", flush=True)

    results.sort(key=lambda r: r["pdb_id"])
    with (args.output_dir / "rnarefine_runtime.tsv").open("w", encoding="utf-8", newline="") as f:
        fields = ["pdb_id", "n_res", "n_chains", "status", "bp_sec", "refine_sec", "elapsed_sec", "drift_rmsd_a", "matched_atoms", "out_sha256"]
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    ok = [r for r in results if r["status"] == "ok"]
    summary = {
        "n_total": len(results),
        "n_ok": len(ok),
        "n_fail": len(results) - len(ok),
        "mode": args.mode,
        "mtime": args.mtime,
        "ltime": args.ltime,
        "mean_sec_ok": round(float(np.mean([r["elapsed_sec"] for r in ok])), 3) if ok else None,
        "mean_sec_all": round(float(np.mean([r["elapsed_sec"] for r in results])), 3) if results else None,
        "mean_drift_ok": round(float(np.mean([r["drift_rmsd_a"] for r in ok])), 4) if ok else None,
    }
    (args.output_dir / "rnarefine_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[RNArefine] DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
