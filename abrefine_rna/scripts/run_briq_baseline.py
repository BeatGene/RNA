#!/usr/bin/env python3
"""Parallel CPU runner for official RNA-BRiQ baseline (Xiong et al., Nat. Commun. 2021).

Pipeline per RNA mmCIF:
  1. Export standard RNA heavy atoms to clean single/multi-chain PDB (A/C/G/U).
  2. Run `BRiQ_AssignSS <in.pdb> <ss.out>` to assign secondary structure (WC/NWC) from input 3D coordinates.
  3. Build BRiQ refinement config (`pdb`, `seq`, `sec`, `nwc`) and run `BRiQ_Refinement <cfg> <out.pdb> <seed>`
     with wall-clock timeout.
  4. Map refined heavy-atom coordinates back onto the original mmCIF (preserving full metadata).
  5. Log exact `status` (`ok`, `timeout_fallback`, `failed_fallback`), TRUE wall-clock `elapsed_sec`
     (never 0.0 s on failure!), heavy-atom drift RMSD, and SHA-256.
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

import gemmi
import numpy as np

from abrefine_rna.constants import ATOM_NAME_TO_ID
from abrefine_rna.data.cif_loader import RES_NAME_TO_ID
from abrefine_rna.scripts.run_qrnas_baseline import _apply_qrnas_pdb_to_cif, _cif_to_qrnas_pdb


def _extract_single_chain_seq(pdb_path: Path) -> str:
    st = gemmi.read_pdb(str(pdb_path))
    id_to_r1 = {0: "A", 1: "C", 2: "G", 3: "U"}
    seq = []
    for ch in st[0]:
        for res in ch:
            rid = RES_NAME_TO_ID.get(res.name.strip().upper())
            if rid is not None:
                seq.append(id_to_r1[rid])
    return "".join(seq)


def _parse_assign_ss(ss_out: Path, fallback_seq: str) -> Tuple[str, str, str]:
    """Parse BRiQ_AssignSS output (lines with seq, wc dot-bracket, nwc dot-bracket)."""
    seq, sec, nwc = fallback_seq, "." * len(fallback_seq), "." * len(fallback_seq)
    if not ss_out.is_file():
        return seq, sec, nwc
    lines = [ln.strip() for ln in ss_out.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    for ln in lines:
        low = ln.lower()
        if low.startswith("seq "):
            seq = ln.split(None, 1)[1].strip()
        elif low.startswith("sec "):
            sec = ln.split(None, 1)[1].strip()
        elif low.startswith("nwc "):
            nwc = ln.split(None, 1)[1].strip()
    # Fallback: plain 3-line format (seq / sec / nwc)
    if len(lines) >= 2 and not any(ln.lower().startswith("sec ") for ln in lines):
        cands = [ln for ln in lines if set(ln) <= set("ACGUacgu")]
        if cands:
            seq = cands[0].upper()
        dbs = [ln for ln in lines if len(ln) == len(seq) and set(ln) <= set(".()[]{}<>")]
        if len(dbs) >= 1:
            sec = dbs[0]
        if len(dbs) >= 2:
            nwc = dbs[1]
    if len(sec) != len(seq):
        sec = "." * len(seq)
    if len(nwc) != len(seq):
        nwc = "." * len(seq)
    return seq, sec, nwc


def run_one_briq(args_tuple: Tuple[str, str, str, str, str, int, int]) -> Dict:
    pid, in_cif_s, out_cif_s, briq_bin_dir_s, briq_data_s, seed, timeout_sec = args_tuple
    in_cif = Path(in_cif_s)
    out_cif = Path(out_cif_s)
    briq_bin = Path(briq_bin_dir_s)
    t0 = time.perf_counter()

    env = os.environ.copy()
    env["BRiQ_DATAPATH"] = briq_data_s
    env["OMP_NUM_THREADS"] = "1"

    try:
        with tempfile.TemporaryDirectory(prefix=f"briq_{pid}_") as tmp:
            tmp_p = Path(tmp)
            in_pdb = tmp_p / "input.pdb"
            ss_out = tmp_p / "ss.out"
            cfg_in = tmp_p / "briq_input.txt"
            out_pdb = tmp_p / "refined.pdb"

            atom_keys = _cif_to_qrnas_pdb(in_cif, in_pdb)
            n_res = len({(c, r) for c, r, _, _ in atom_keys})
            # BRiQ refinement expects single contiguous chain; check chain count
            chains = sorted({c for c, _, _, _ in atom_keys})
            if len(chains) != 1:
                elapsed = round(time.perf_counter() - t0, 3)
                out_cif.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(in_cif, out_cif)
                return {
                    "pdb_id": pid, "n_res": n_res, "n_chains": len(chains),
                    "status": f"skipped_multichain:{len(chains)}",
                    "elapsed_sec": elapsed, "drift_rmsd_a": 0.0,
                    "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
                }

            # Step 1: Assign SS
            fallback_seq = _extract_single_chain_seq(in_pdb)
            p_ss = subprocess.run(
                [str(briq_bin / "BRiQ_AssignSS"), str(in_pdb), str(ss_out)],
                cwd=str(tmp_p), env=env, capture_output=True, text=True, timeout=min(60, timeout_sec),
            )
            seq, sec, nwc = _parse_assign_ss(ss_out, fallback_seq)

            cfg_in.write_text(
                f"pdb {in_pdb}\nseq {seq}\nsec {sec}\nnwc {nwc}\n",
                encoding="utf-8",
            )

            # Step 2: Run BRiQ_Refinement
            remaining = max(10, int(timeout_sec - (time.perf_counter() - t0)))
            p_ref = subprocess.run(
                [str(briq_bin / "BRiQ_Refinement"), str(cfg_in), str(out_pdb), str(seed)],
                cwd=str(tmp_p), env=env, capture_output=True, text=True, timeout=remaining,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            if p_ref.returncode != 0 or not out_pdb.is_file() or out_pdb.stat().st_size < 100:
                out_cif.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(in_cif, out_cif)
                err_msg = (p_ref.stderr or p_ref.stdout or f"rc={p_ref.returncode}").strip().replace("\n", " ")[:180]
                return {
                    "pdb_id": pid, "n_res": n_res, "n_chains": 1,
                    "status": f"failed_fallback:{err_msg}",
                    "elapsed_sec": elapsed, "drift_rmsd_a": 0.0,
                    "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
                }

            stats = _apply_qrnas_pdb_to_cif(in_cif, out_pdb, out_cif)
            return {
                "pdb_id": pid, "n_res": n_res, "n_chains": 1,
                "status": "ok",
                "elapsed_sec": elapsed,
                "drift_rmsd_a": round(float(stats.get("mean_disp_a", 0.0)), 4),
                "matched_atoms": int(stats.get("matched_atoms", 0)),
                "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
            }
    except subprocess.TimeoutExpired:
        elapsed = round(time.perf_counter() - t0, 3)
        out_cif.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(in_cif, out_cif)
        return {
            "pdb_id": pid, "n_res": -1, "n_chains": -1,
            "status": f"timeout_fallback:{timeout_sec}s",
            "elapsed_sec": elapsed, "drift_rmsd_a": 0.0,
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        out_cif.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(in_cif, out_cif)
        return {
            "pdb_id": pid, "n_res": -1, "n_chains": -1,
            "status": f"error_fallback:{type(exc).__name__}:{str(exc)[:140]}",
            "elapsed_sec": elapsed, "drift_rmsd_a": 0.0,
            "out_sha256": hashlib.sha256(out_cif.read_bytes()).hexdigest(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel RNA-BRiQ refinement baseline runner.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--briq-bin-dir", type=Path, default=Path("/workspace/runs/tools/RNA-BRiQ/build/bin"))
    parser.add_argument("--briq-data-dir", type=Path, default=Path("/workspace/runs/tools/BRiQ_data"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--id-col", type=str, default="pdb_id")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    allowed = None
    if args.manifest is not None:
        with args.manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
            col = "target_id" if "target_id" in rows[0] else (args.id_col if args.id_col in rows[0] else "pdb_id")
            allowed = {r[col].upper() for r in rows}

    jobs = []
    for cif in sorted(args.input_dir.glob("*.cif")):
        pid = cif.stem.upper()
        if allowed is not None and pid not in allowed:
            continue
        jobs.append((pid, str(cif), str(args.output_dir / f"{pid}.cif"), str(args.briq_bin_dir), str(args.briq_data_dir), args.seed, args.timeout))

    print(f"[RNA-BRiQ] Launching {len(jobs)} targets (workers={args.workers}, timeout={args.timeout}s)...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one_briq, j): j[0] for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"  {r['pdb_id']:14s}: {r['status'][:45]:45s} | drift={r['drift_rmsd_a']:.4f}A | {r['elapsed_sec']:.1f}s", flush=True)

    results.sort(key=lambda r: r["pdb_id"])
    with (args.output_dir / "briq_runtime.tsv").open("w", encoding="utf-8", newline="") as f:
        fields = ["pdb_id", "n_res", "n_chains", "status", "elapsed_sec", "drift_rmsd_a", "matched_atoms", "out_sha256"]
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    ok = [r for r in results if r["status"] == "ok"]
    summary = {
        "n_total": len(results),
        "n_ok": len(ok),
        "n_fail": len(results) - len(ok),
        "mean_sec_ok": round(float(np.mean([r["elapsed_sec"] for r in ok])), 3) if ok else None,
        "mean_sec_all": round(float(np.mean([r["elapsed_sec"] for r in results])), 3) if results else None,
        "mean_drift_ok": round(float(np.mean([r["drift_rmsd_a"] for r in ok])), 4) if ok else None,
    }
    (args.output_dir / "briq_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[RNA-BRiQ] DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
