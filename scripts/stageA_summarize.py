#!/usr/bin/env python3
"""Stage A.2 summary: coordinate reproducibility, OpenMM v1 vs v2 audit, unified E2E timing, and exact paired stats."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import gemmi
import numpy as np

from abrefine_rna.evaluation.pt_rescore import apply_holm, summarize_paired_diffs


def coord_diff_dir(dir_a: Path, dir_b: Path, pids: list[str]) -> dict:
    per_target = []
    for pid in pids:
        fa, fb = dir_a / f"{pid}.cif", dir_b / f"{pid}.cif"
        sa, sb = gemmi.read_structure(str(fa)), gemmi.read_structure(str(fb))
        ca, cb = [], []
        for ch_a, ch_b in zip(sa[0], sb[0]):
            for r_a, r_b in zip(ch_a, ch_b):
                for a_a, a_b in zip(r_a, r_b):
                    if a_a.element.name.upper() in ("H", "D"):
                        continue
                    ca.append([a_a.pos.x, a_a.pos.y, a_a.pos.z])
                    cb.append([a_b.pos.x, a_b.pos.y, a_b.pos.z])
        da = np.linalg.norm(np.array(ca, dtype=np.float64) - np.array(cb, dtype=np.float64), axis=1)
        per_target.append({
            "pid": pid,
            "n_atoms": int(len(da)),
            "mean_diff_a": float(da.mean()),
            "max_diff_a": float(da.max()),
            "rmsd_a": float(np.sqrt(np.mean(da ** 2))),
        })
    return {
        "n_targets": len(per_target),
        "mean_of_mean_diff_a": round(float(np.mean([x["mean_diff_a"] for x in per_target])), 6),
        "max_of_mean_diff_a": round(float(np.max([x["mean_diff_a"] for x in per_target])), 6),
        "max_atom_diff_a": round(float(np.max([x["max_diff_a"] for x in per_target])), 6),
        "mean_rmsd_a": round(float(np.mean([x["rmsd_a"] for x in per_target])), 6),
    }


def main() -> None:
    root = Path("/workspace/runs/stageA_audit")
    scores = root / "scores"
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    ro = Path("/storage9920/home/tinghao.xia")

    print("=== 1. ALL METHOD SUMMARIES ===")
    all_sums = []
    for p in sorted(scores.glob("*.summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        all_sums.append(d)
        print(
            f"{d['method']:22s} | n={d['n_scored']:2d}/{d['n_total']:2d} | "
            f"lDDT={d['lddt_mean']:.6f} | lDDT_ns={d['lddt_no_stereo_mean']:.6f} | "
            f"TM={d['tm_score_mean']:.6f} | GDT={d['gdt_ts_mean']:.6f} | "
            f"C3={d['c3_rmsd_mean']:.5f} | AA={d['all_atom_rmsd_mean']:.5f} | "
            f"viol(any/cl/bd/an)={d['viol_any_targets']}/{d['viol_clashes_nz_targets']}/"
            f"{d['viol_bad_bonds_nz_targets']}/{d['viol_bad_angles_nz_targets']}"
        )
    (out / "stageA_all_summaries.json").write_text(json.dumps(all_sums, indent=2) + "\n", encoding="utf-8")

    print("\n=== 2. COORDINATE REPRODUCIBILITY (H200 REPRO VS HISTORICAL CIFS) ===")
    val_pids = [j["pid"] for j in json.loads((root / "indices/val_clean_69.json").read_text())]
    test_pids = [j["pid"] for j in json.loads((root / "indices/test_frozen_67.json").read_text())]

    repro_checks = {
        "val69_ep06_1step_repro_vs_hist": coord_diff_dir(
            root / "val69_repro_ep06_1step",
            ro / "abrefine_rna_runs/phase3_r1_6A_geom_only_10ep/val_cifs_ep06",
            val_pids,
        ),
        "val69_ep10_1step_repro_vs_hist": coord_diff_dir(
            root / "val69_repro_ep10_1step",
            ro / "abrefine_rna_runs/phase3_r1_6A_geom_only_10ep/val_cifs_ep10",
            val_pids,
        ),
        "test67_ep06_1step_repro_vs_hist": coord_diff_dir(
            root / "test67_repro_ep06_1step",
            ro / "abrefine_rna_runs/phase5_test_frozen/abrefine_1step",
            test_pids,
        ),
        "test67_ep06_2step_repro_vs_hist": coord_diff_dir(
            root / "test67_repro_ep06_2step",
            ro / "abrefine_rna_runs/phase5_test_frozen/abrefine_2step",
            test_pids,
        ),
    }
    for k, v in repro_checks.items():
        print(f"  {k}: {v}")
    (out / "stageA_coord_repro.json").write_text(json.dumps(repro_checks, indent=2) + "\n", encoding="utf-8")

    print("\n=== 3. UNIFIED H200 END-TO-END TIMING & OPENMM V1/V2 RELIABILITY ===")
    timings = {}
    for k, p in [
        ("val69_ep06_1step", root / "val69_repro_ep06_1step/infer_summary.json"),
        ("val69_ep10_1step", root / "val69_repro_ep10_1step/infer_summary.json"),
        ("test67_ep06_1step", root / "test67_repro_ep06_1step/infer_summary.json"),
        ("test67_ep06_2step", root / "test67_repro_ep06_2step/infer_summary.json"),
        ("test67_ep10_2step", root / "test67_repro_ep10_2step/infer_summary.json"),
    ]:
        timings[k] = json.loads(p.read_text())
    for k, p in [
        ("test67_openmm_v1_raw", root / "test67_openmm_v1_raw/relax_summary.json"),
        ("test67_openmm_v1_1step", root / "test67_openmm_v1_ep06_1step/relax_summary.json"),
        ("test67_openmm_v2_raw", root / "test67_openmm_v2_raw/relax_summary.json"),
        ("test67_openmm_v2_1step", root / "test67_openmm_v2_ep06_1step/relax_summary.json"),
    ]:
        arr = json.loads(p.read_text())
        ok = [r for r in arr if str(r["status"]).startswith("ok")]
        fail = [r for r in arr if not str(r["status"]).startswith("ok")]
        zero_drift = [r["pdb_id"] for r in ok if float(r.get("drift_rmsd_a", 0.0)) == 0.0]
        timings[k] = {
            "n_total": len(arr),
            "n_ok": len(ok),
            "n_fail": len(fail),
            "failed_pids": [r["pdb_id"] for r in fail],
            "failed_reasons": {r["pdb_id"]: r["status"][:140] for r in fail},
            "zero_drift_ok_pids": zero_drift,
            "mean_e2e_sec_ok": round(float(np.mean([r["elapsed_sec"] for r in ok])), 4) if ok else None,
            "mean_e2e_sec_all": round(float(np.mean([r["elapsed_sec"] for r in arr])), 4) if arr else None,
            "max_e2e_sec_ok": round(float(np.max([r["elapsed_sec"] for r in ok])), 4) if ok else None,
            "mean_drift_a_ok": round(float(np.mean([r["drift_rmsd_a"] for r in ok])), 4) if ok else None,
        }
    print(json.dumps(timings, indent=2))
    (out / "stageA_timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")

    print("\n=== 4. EXACT PAIRED STATS (TEST67 & SCREENED64, ALL & PAIRED_SUCCESS) ===")
    def load_tsv(name: str) -> dict:
        with (scores / f"test67_{name}.tsv").open(encoding="utf-8", newline="") as f:
            return {r["pid"].upper(): r for r in csv.DictReader(f, delimiter="\t")}

    screened64 = sorted(set(test_pids) - {"9C6J", "9QTJ", "9G4I"})
    assert len(screened64) == 64

    om_v1_raw_ok = {
        r["pdb_id"].upper()
        for r in json.loads((root / "test67_openmm_v1_raw/relax_summary.json").read_text())
        if str(r["status"]).startswith("ok")
    }
    om_v1_1s_ok = {
        r["pdb_id"].upper()
        for r in json.loads((root / "test67_openmm_v1_ep06_1step/relax_summary.json").read_text())
        if str(r["status"]).startswith("ok")
    }

    pairs_to_eval = [
        ("repro_ep06_2step", "input", "all", test_pids),
        ("repro_ep06_2step", "openmm_v1_raw", "all", test_pids),
        ("repro_ep06_2step", "openmm_v1_raw", "paired_success", sorted(om_v1_raw_ok)),
        ("repro_ep06_2step", "openmm_v2_raw", "all", test_pids),
        ("repro_ep06_2step", "openmm_v2_raw", "screened64", screened64),
        ("openmm_v1_1step", "openmm_v1_raw", "all", test_pids),
        ("openmm_v1_1step", "openmm_v1_raw", "paired_success", sorted(om_v1_raw_ok & om_v1_1s_ok)),
        ("openmm_v2_1step", "openmm_v2_raw", "all", test_pids),
        ("openmm_v2_1step", "openmm_v2_raw", "screened64", screened64),
        ("openmm_v2_raw", "openmm_v1_raw", "all", test_pids),
        ("openmm_v2_1step", "openmm_v1_1step", "all", test_pids),
        ("openmm_v2_1step", "input", "all", test_pids),
        ("repro_ep10_2step", "repro_ep06_2step", "all", test_pids),
    ]

    paired_rows = []
    metrics = ["lddt", "lddt_no_stereo", "tm_score", "gdt_ts", "c3_rmsd", "all_atom_rmsd"]
    for m_name, c_name, scope, pids in pairs_to_eval:
        mm, cm = load_tsv(m_name), load_tsv(c_name)
        block = []
        for met in metrics:
            x = np.array([float(mm[p][met]) for p in pids], dtype=np.float64)
            y = np.array([float(cm[p][met]) for p in pids], dtype=np.float64)
            d = (x - y) * (-1.0 if "rmsd" in met else 1.0)
            st = summarize_paired_diffs(d)
            block.append({
                "method": m_name,
                "control": c_name,
                "scope": scope,
                "metric": met,
                "method_mean": round(float(x.mean()), 6),
                "control_mean": round(float(y.mean()), 6),
                **st,
            })
        apply_holm(block, p_key="p", out_key="holm6")
        paired_rows.extend(block)
        ld = block[0]
        c3 = block[4]
        aa = block[5]
        print(
            f"  {m_name:18s} vs {c_name:15s} [{scope:14s}, n={len(pids):2d}] | "
            f"ΔlDDT={ld['improvement']:+.6f} [{ld['ci_low']:+.6f},{ld['ci_high']:+.6f}] "
            f"W/T/L={ld['wins']}/{ld['ties']}/{ld['losses']} p={ld['p']:.4g} (holm6={ld['holm6']:.4g}) | "
            f"ΔC3={c3['improvement']:+.5f} p={c3['p']:.4g} | ΔAA={aa['improvement']:+.5f} p={aa['p']:.4g}"
        )

    with (out / "stageA_paired_stats.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(paired_rows)

    print("\n=== 5. CASE AUDIT: 3 MODIFIED-RESIDUE TARGETS (9BCI, 9BLM, 9G4R) V1 vs V2 ===")
    for pid in ("9BCI", "9BLM", "9G4R", "9E74", "9KGG", "9EWW", "9G7C"):
        row_in = load_tsv("input")[pid]
        row_v1r = load_tsv("openmm_v1_raw")[pid]
        row_v2r = load_tsv("openmm_v2_raw")[pid]
        row_v1h = load_tsv("openmm_v1_1step")[pid]
        row_v2h = load_tsv("openmm_v2_1step")[pid]
        print(
            f"  {pid}: in={float(row_in['lddt']):.4f} | "
            f"v1_raw={float(row_v1r['lddt']):.4f} -> v2_raw={float(row_v2r['lddt']):.4f} "
            f"(Δ={float(row_v2r['lddt'])-float(row_v1r['lddt']):+.4f}, viol {row_v1r['has_any_violation']}->{row_v2r['has_any_violation']}) | "
            f"v1_hyb={float(row_v1h['lddt']):.4f} -> v2_hyb={float(row_v2h['lddt']):.4f} "
            f"(Δ={float(row_v2h['lddt'])-float(row_v1h['lddt']):+.4f}, viol {row_v1h['has_any_violation']}->{row_v2h['has_any_violation']})"
        )


if __name__ == "__main__":
    main()
