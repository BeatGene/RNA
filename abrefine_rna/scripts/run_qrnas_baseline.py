#!/usr/bin/env python3
"""Step 6.3 (N3): Parallel CPU runner for external QRNAS baseline on `test_frozen (67)`.

Converts each input mmCIF -> clean PDB (standard RNA residue & atom names), runs compiled `QRNA`
with official forcefield & base-pair restraint detection (SSDETECT=1, SSCONSTR=1), maps refined
heavy-atom coordinates back onto the original mmCIF (preserving full chain/residue metadata),
and logs per-target wall-clock runtime and convergence diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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

ID_TO_RES1 = {0: "A", 1: "C", 2: "G", 3: "U"}
# QRNAS Amber forcefield uses O1P/O2P or OP1/OP2; map back cleanly when reading output PDB
QRNA_ATOM_ALIAS = {"O1P": "OP1", "O2P": "OP2", "O5*": "O5'", "C5*": "C5'", "C4*": "C4'", "O4*": "O4'",
                   "C3*": "C3'", "O3*": "O3'", "C2*": "C2'", "O2*": "O2'", "C1*": "C1'"}


def _cif_to_qrnas_pdb(in_cif: Path, out_pdb: Path) -> List[Tuple[str, int, str, str]]:
    """Export canonical RNA heavy atoms from mmCIF into clean PDB for QRNAS.

    Returns index mapping: list of (chain_name, sequential_res_num, atom_name, res1) in order.
    """
    st = gemmi.read_structure(str(in_cif))
    model0 = st[0]
    out_st = gemmi.Structure()
    out_st.name = in_cif.stem[:4]
    out_m = gemmi.Model("1")
    atom_keys: List[Tuple[str, int, str, str]] = []

    chain_idx = 0
    for chain in model0:
        cname = chain.name[:1] if chain.name else chr(ord("A") + (chain_idx % 26))
        out_c = gemmi.Chain(cname)
        seq_num = 0
        for res in chain:
            rname = res.name.strip().upper()
            if rname not in RES_NAME_TO_ID:
                continue
            r1 = ID_TO_RES1[RES_NAME_TO_ID[rname]]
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
            seq_num += 1
            out_r = gemmi.Residue()
            out_r.name = r1
            out_r.seqid = gemmi.SeqId(seq_num, " ")
            for an in sorted(seen.keys(), key=lambda x: ATOM_NAME_TO_ID[x]):
                a_src = seen[an]
                a_dst = gemmi.Atom()
                a_dst.name = an
                a_dst.element = a_src.element
                a_dst.pos = a_src.pos
                a_dst.occ = 1.0
                a_dst.b_iso = float(a_src.b_iso)
                out_r.add_atom(a_dst)
                atom_keys.append((cname, seq_num, an, r1))
            out_c.add_residue(out_r)
        if len(out_c) > 0:
            out_m.add_chain(out_c)
            chain_idx += 1

    out_st.add_model(out_m)
    out_st.write_pdb(str(out_pdb))
    return atom_keys


def _apply_qrnas_pdb_to_cif(in_cif: Path, refined_pdb: Path, out_cif: Path) -> Dict:
    """Copy heavy-atom coordinates from QRNAS output PDB back onto original mmCIF."""
    st_ref = gemmi.read_structure(str(refined_pdb))
    if len(st_ref) == 0:
        raise RuntimeError(f"Empty QRNAS output PDB: {refined_pdb}")

    # Collect refined heavy atoms keyed by (chain_order_idx, seq_res_idx_1based, canonical_atom_name)
    ref_coords: Dict[Tuple[int, int, str], gemmi.Position] = {}
    for ci, chain in enumerate(st_ref[0]):
        ri_seq = 0
        for res in chain:
            rname = res.name.strip().upper()
            if rname not in RES_NAME_TO_ID:
                continue
            ri_seq += 1
            for atom in res:
                el = atom.element.name.strip().upper()
                if el in ("H", "D"):
                    continue
                an = atom.name.strip().upper()
                an = QRNA_ATOM_ALIAS.get(an, an)
                if an in ATOM_NAME_TO_ID:
                    ref_coords[(ci, ri_seq, an)] = atom.pos

    st_orig = gemmi.read_structure(str(in_cif))
    matched, total = 0, 0
    disps = []
    ci_valid = 0
    for chain in st_orig[0]:
        ri_seq = 0
        any_res = False
        for res in chain:
            rname = res.name.strip().upper()
            if rname not in RES_NAME_TO_ID:
                continue
            seen = set()
            heavy = []
            for atom in res:
                el = atom.element.name.strip().upper()
                if el in ("H", "D"):
                    continue
                an = atom.name.strip().upper()
                if an not in ATOM_NAME_TO_ID or an in seen:
                    continue
                seen.add(an)
                heavy.append((an, atom))
            if len(heavy) < 3:
                continue
            any_res = True
            ri_seq += 1
            for an, atom in heavy:
                total += 1
                pos_new = ref_coords.get((ci_valid, ri_seq, an))
                if pos_new is not None:
                    d = atom.pos.dist(pos_new)
                    disps.append(d)
                    atom.pos = pos_new
                    matched += 1
        if any_res:
            ci_valid += 1

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    st_orig.make_mmcif_document().write_file(str(out_cif))
    return {
        "matched_atoms": matched,
        "total_atoms": total,
        "match_ratio": round(matched / float(max(1, total)), 4),
        "mean_disp_a": round(float(np.mean(disps)), 4) if disps else 0.0,
    }


def _run_one_qrnas(task: Tuple[str, int, str, str, str, int, int]) -> Dict:
    pdb_id, length, in_cif_s, out_cif_s, qrnas_dir_s, nsteps, timeout_s = task
    in_cif = Path(in_cif_s)
    out_cif = Path(out_cif_s)
    qrnas_dir = Path(qrnas_dir_s)
    qrna_bin = qrnas_dir / "QRNA"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"qrnas_{pdb_id}_") as tmp:
        tmp_p = Path(tmp)
        in_pdb = tmp_p / f"{pdb_id}.pdb"
        out_pdb = tmp_p / f"{pdb_id}_out.pdb"
        cfg_file = tmp_p / "cfg.txt"

        _cif_to_qrnas_pdb(in_cif, in_pdb)
        cfg_file.write_text(
            f"NSTEPS {nsteps}\n"
            f"WRITEFREQ {min(100, nsteps)}\n"
            f"CUTOFF 12.0\n"
            f"ELECTR 1\n"
            f"VDW 1\n"
            f"HBONDS 1\n"
            f"SSDETECT 1\n"
            f"SSCONSTR 1\n"
            f"BLOWGUARD 1\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["QRNAS_FF_DIR"] = str(qrnas_dir / "forcefield")
        status = "ok"
        err_msg = ""
        try:
            proc = subprocess.run(
                [str(qrna_bin), "-i", str(in_pdb), "-o", str(out_pdb), "-c", str(cfg_file)],
                cwd=str(qrnas_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0 or not out_pdb.is_file() or out_pdb.stat().st_size == 0:
                status = f"rc_{proc.returncode}"
                err_msg = (proc.stderr or proc.stdout)[-300:]
        except subprocess.TimeoutExpired:
            # Check if QRNAS already wrote an intermediate output PDB; if not, mark timeout
            if not (out_pdb.is_file() and out_pdb.stat().st_size > 0):
                status = "timeout"
                err_msg = f"Exceeded {timeout_s}s"
            else:
                status = "timeout_partial"

        elapsed = time.perf_counter() - t0
        if out_pdb.is_file() and out_pdb.stat().st_size > 0:
            meta = _apply_qrnas_pdb_to_cif(in_cif, out_pdb, out_cif)
        else:
            # Fallback: copy input CIF cleanly so downstream evaluation doesn't crash, flag status
            st = gemmi.read_structure(str(in_cif))
            out_cif.parent.mkdir(parents=True, exist_ok=True)
            st.make_mmcif_document().write_file(str(out_cif))
            meta = {"matched_atoms": 0, "total_atoms": 0, "match_ratio": 0.0, "mean_disp_a": 0.0}

    return {
        "pdb_id": pdb_id,
        "length": length,
        "status": status,
        "elapsed_sec": round(elapsed, 3),
        **meta,
        "error": err_msg.replace("\n", " ")[:180],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run compiled QRNAS baseline in parallel on CPU.")
    parser.add_argument("--manifest", type=Path, default=Path("data_manifests/test_frozen.tsv"))
    parser.add_argument("--structures-dir", type=Path, default=Path("/remote-home/tinghaoxia/True_XiaTinghao/work/local_cifs/test"))
    parser.add_argument("--qrnas-dir", type=Path, default=Path("/remote-home/tinghaoxia/True_XiaTinghao/work/QRNAS-master"))
    parser.add_argument("--out-dir", type=Path, default=Path("/remote-home/tinghaoxia/True_XiaTinghao/work/runs/qrnas_test_frozen"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/phase6_prep"))
    parser.add_argument("--nsteps", type=int, default=1000)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8"), delimiter="\t"))
    id_col = "target_id" if "target_id" in rows[0] else "pdb_id"
    len_col = "length" if "length" in rows[0] else ("length_pred" if "length_pred" in rows[0] else "length_native")
    tasks = []
    for row in rows:
        pid = row[id_col].upper()
        length = int(row.get(len_col, 0) or 0)
        cand1 = args.structures_dir / f"{pid}.cif"
        cand2 = args.structures_dir / pid / "input.cif"
        in_cif = cand1 if cand1.is_file() else cand2
        if in_cif.is_file():
            tasks.append((pid, length, str(in_cif), str(args.out_dir / f"{pid}.cif"), str(args.qrnas_dir), args.nsteps, args.timeout))

    t_all = time.perf_counter()
    results: List[Dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one_qrnas, t) for t in tasks]
        for idx, f in enumerate(as_completed(futs), start=1):
            rec = f.result()
            results.append(rec)
            print(
                f"[QRNAS {idx:2d}/{len(tasks)}] {rec['pdb_id']} (L={rec['length']:3d}) | {rec['status']:10s} "
                f"| {rec['elapsed_sec']:6.2f}s | match={rec['match_ratio']:.3f} | disp={rec['mean_disp_a']:.3f} A",
                flush=True,
            )

    results.sort(key=lambda r: r["pdb_id"])
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = args.report_dir / "qrnas_test_frozen_runtime.tsv"
    with tsv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(results)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "relax_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    ok_recs = [r for r in results if r["status"] == "ok"]
    summary = {
        "n_total": len(results),
        "n_ok": len(ok_recs),
        "nsteps": args.nsteps,
        "ok_mean_sec": float(np.mean([r["elapsed_sec"] for r in ok_recs])) if ok_recs else None,
        "workers": args.workers,
        "wall_clock_total_sec": round(time.perf_counter() - t_all, 2),
        "per_rna_mean_sec": round(float(np.mean([r["elapsed_sec"] for r in results])), 2),
        "per_rna_median_sec": round(float(np.median([r["elapsed_sec"] for r in results])), 2),
        "mean_disp_a": round(float(np.mean([r["mean_disp_a"] for r in ok_recs])), 4) if ok_recs else 0.0,
        "mean_match_ratio": round(float(np.mean([r["match_ratio"] for r in ok_recs])), 4) if ok_recs else 0.0,
    }
    (args.report_dir / "qrnas_test_frozen_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[QRNAS SUMMARY]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
