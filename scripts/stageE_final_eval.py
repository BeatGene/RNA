#!/usr/bin/env python3
"""Stage E: One-Shot Locked Final Blind Evaluation Across All 4 Benchmarks + 3-Seed Test Stability.

Evaluates locked ABRefine-RNA v2 (`n5n6_tightrb_ccd_seed42/epoch_10.pt`) in both pure-neural
(`v2_2step`) and hybrid (`v2_2step_omm`) regimes across:
  1. test_frozen_67 (all 67, screened64, and per-target <2 A high-quality subset table)
  2. foldbench_15 (all 15, single_chain_10, extra6_not_in_test67)
  3. casp_rna (all 18, low_homology 15)
  4. rna_puzzles (all 15, low_homology 5)

Also evaluates N4 PDB CCD 3-seed checkpoints (seeds 42/137/2026) on test_frozen_67 (all & screened64)
for test-set 3-seed mean ± std, and merges all Stage B peer methods (Input, OpenMM v2, QRNAS,
RNA-BRiQ, RNArefine 2026, ABRefine v1) into unified master summary and paired statistics tables.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from abrefine_rna.evaluation.pt_rescore import apply_holm, summarize_paired_diffs
from abrefine_rna.evaluation.rna_interactions import evaluate_pair_cif

RO = Path(os.environ.get("ABREFINE_RO_ROOT", "/data/ro"))
OST_PY = Path(os.environ.get("OST_PYTHON", str(RO / "miniconda3/envs/foldbench/bin/python")))
NATIVE_DIR = Path(os.environ.get("ABREFINE_NATIVE_DIR", str(RO / "pdb_data")))
TEST_MANIFEST = Path(os.environ.get("ABREFINE_TEST_MANIFEST", str(RO / "data_manifests/test_frozen.tsv")))
TEST_PT_DIR = Path(os.environ.get("ABREFINE_TEST_PT_DIR", str(RO / "Data_PT_V2/test")))
TEST_PT_INDEX = Path(os.environ.get("ABREFINE_TEST_PT_INDEX", "/workspace/runs/stageA_audit/indices/test_frozen_67.json"))
STAGEB = Path(os.environ.get("ABREFINE_STAGEB_ROOT", "/workspace/runs/stageB_bench"))
EXT = Path(os.environ.get("ABREFINE_EXT_OUT_ROOT", "/data/external_benchmarks"))
STAGEE = Path(os.environ.get("ABREFINE_STAGEE_ROOT", "/workspace/runs/stageE_final"))

V2_CKPT = Path("/workspace/runs/stageC/n5n6_tightrb_ccd_seed42/epoch_10.pt")
CCD_CKPTS = {
    42: Path("/workspace/runs/stageC/ccd_seed42/epoch_06.pt"),
    137: Path("/workspace/runs/stageC/ccd_seed137/epoch_06.pt"),
    2026: Path("/workspace/runs/stageC/ccd_seed2026/epoch_06.pt"),
}
OVERLAP3 = {"9C6J", "9QTJ", "9G4I"}


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
    full = os.environ.copy()
    full.setdefault("PYTHONPATH", "/workspace/RNA")
    full.setdefault("ABREFINE_DATA_V2_ROOT", str(RO / "Data_V2"))
    full.setdefault("ABREFINE_NATIVE_ROOT", str(NATIVE_DIR))
    if env:
        full.update(env)
    subprocess.run(cmd, check=True, env=full)


def _eval_inf_one(task: Tuple[str, str, str]) -> Dict:
    pid, pred_s, nat_s = task
    try:
        res = evaluate_pair_cif(Path(pred_s), Path(nat_s))
        return {"pid": pid, **res, "inf_error": ""}
    except Exception as exc:
        return {"pid": pid, "inf_error": f"{type(exc).__name__}:{str(exc)[:120]}"}


def compute_inf_tsv(pids: List[str], pred_dir: Path, nat_map: Dict[str, Path], out_tsv: Path, workers: int = 16) -> Dict[str, Dict]:
    if not out_tsv.is_file():
        out_tsv.parent.mkdir(parents=True, exist_ok=True)
        tasks = []
        for p in pids:
            pc = pred_dir / f"{p}.cif"
            if not pc.is_file():
                pc = pred_dir / f"{p.lower()}.cif"
            tasks.append((p, str(pc), str(nat_map[p])))
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_eval_inf_one, t) for t in tasks]):
                rows.append(fut.result())
        rows.sort(key=lambda x: x["pid"])
        fnames = sorted({k for r in rows for k in r.keys()})
        with out_tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter="\t")
            w.writeheader()
            w.writerows(rows)
    out = {}
    with out_tsv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["pid"].upper()] = r
    return out


def infer_test67_and_score(name: str, ckpt: Path, apply_omm: bool, workers: int = 16) -> Tuple[Path, Path, float, int]:
    base_name = name[:-4] if (apply_omm and name.endswith("_omm")) else name
    cif_base = STAGEE / "test_frozen_67" / "cifs" / base_name
    if not (cif_base / "infer_summary.json").is_file():
        run_cmd([
            "python", "/workspace/RNA/abrefine_rna/scripts/infer_iterative.py",
            "--checkpoint", str(ckpt),
            "--manifest", str(TEST_MANIFEST),
            "--data-pt-dir", str(TEST_PT_DIR),
            "--output-dir", str(cif_base),
            "--step-scales", "1.0,0.5",
        ])
    t_inf = float(json.loads((cif_base / "infer_summary.json").read_text())["mean_e2e_sec_per_rna"])

    if apply_omm:
        cif_dir = STAGEE / "test_frozen_67" / "cifs" / name
        if not (cif_dir / "relax_summary.json").is_file():
            run_cmd([
                "/usr/local/bin/openmm-python", "/workspace/RNA/abrefine_rna/scripts/openmm_short_relax_v2.py",
                "--input-dir", str(cif_base),
                "--output-dir", str(cif_dir),
                "--platform", "CUDA", "--max-iterations", "80", "--k-restraint", "500.0",
            ])
        arr = json.loads((cif_dir / "relax_summary.json").read_text())
        n_ok = sum(1 for r in arr if str(r.get("status", "")).startswith("ok"))
        t_tot = round(t_inf + float(np.mean([float(r["elapsed_sec"]) for r in arr])), 4)
    else:
        cif_dir = cif_base
        n_ok = 67
        t_tot = round(t_inf, 4)

    sc_tsv = STAGEE / "test_frozen_67" / "scores" / f"{name}_pt_scores.tsv"
    if not sc_tsv.is_file():
        sc_tsv.parent.mkdir(parents=True, exist_ok=True)
        run_cmd([
            str(OST_PY), "/workspace/RNA/abrefine_rna/evaluation/pt_rescore.py", "score-pt",
            "--pt-index-json", str(TEST_PT_INDEX),
            "--native-dir", str(NATIVE_DIR),
            "--pred-dir", str(cif_dir),
            "--method-name", name,
            "--output-tsv", str(sc_tsv),
            "--workers", str(workers),
        ])
    return cif_dir, sc_tsv, t_tot, n_ok


def infer_ext_and_score(ds: str, name: str, ckpt: Path, apply_omm: bool, workers: int = 16) -> Tuple[Path, Path, float, int]:
    mf = EXT / ds / "manifest.tsv"
    in_dir = EXT / ds / "pred"
    nat_dir = EXT / ds / "native"
    n_tot = len(list(csv.DictReader(mf.open(encoding="utf-8"), delimiter="\t")))

    base_name = name[:-4] if (apply_omm and name.endswith("_omm")) else name
    cif_base = STAGEE / ds / "cifs" / base_name
    if not (cif_base / "infer_summary.json").is_file():
        run_cmd([
            "python", "/workspace/RNA/abrefine_rna/scripts/infer_raw_cif.py",
            "--checkpoint", str(ckpt),
            "--manifest", str(mf),
            "--input-dir", str(in_dir),
            "--output-dir", str(cif_base),
            "--step-scales", "1.0,0.5",
        ])
    t_inf = float(json.loads((cif_base / "infer_summary.json").read_text())["mean_e2e_sec"])

    if apply_omm:
        cif_dir = STAGEE / ds / "cifs" / name
        if not (cif_dir / "relax_summary.json").is_file():
            run_cmd([
                "/usr/local/bin/openmm-python", "/workspace/RNA/abrefine_rna/scripts/openmm_short_relax_v2.py",
                "--input-dir", str(cif_base),
                "--output-dir", str(cif_dir),
                "--platform", "CUDA", "--max-iterations", "80", "--k-restraint", "500.0",
            ])
        arr = json.loads((cif_dir / "relax_summary.json").read_text())
        n_ok = sum(1 for r in arr if str(r.get("status", "")).startswith("ok"))
        t_tot = round(t_inf + float(np.mean([float(r["elapsed_sec"]) for r in arr])), 4)
    else:
        cif_dir = cif_base
        n_ok = n_tot
        t_tot = round(t_inf, 4)

    sc_tsv = STAGEE / ds / "scores" / f"{name}_ost_scores.tsv"
    if not sc_tsv.is_file():
        sc_tsv.parent.mkdir(parents=True, exist_ok=True)
        run_cmd([
            str(OST_PY), "/workspace/RNA/abrefine_rna/evaluation/external_eval.py",
            "--manifest", str(mf),
            "--pred-dir", str(cif_dir),
            "--native-dir", str(nat_dir),
            "--method-name", name,
            "--output-tsv", str(sc_tsv),
            "--workers", str(workers),
        ])
    return cif_dir, sc_tsv, t_tot, n_ok


def load_per_target_combined(sc_tsv: Path, inf_map: Dict[str, Dict]) -> Dict[str, Dict]:
    out = {}
    with sc_tsv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = (r.get("pid") or r.get("pdb_id") or r.get("target_id") or "").upper()
            rec = dict(r)
            if pid in inf_map:
                for k in ("inf_all", "inf_wc", "inf_nwc", "inf_stack"):
                    if k in inf_map[pid]:
                        rec[k] = inf_map[pid][k]
            out[pid] = rec
    return out


def summarize_subset(per_t: Dict[str, Dict], pids: List[str], n_ok_set: Set[str], mean_sec: float) -> Dict:
    def _vals(col: str) -> List[float]:
        vs = []
        for p in pids:
            v = per_t[p].get(col, "")
            if v not in ("", "nan", None):
                fv = float(v)
                if math.isfinite(fv):
                    vs.append(fv)
        return vs

    def _mean(col: str) -> float:
        vs = _vals(col)
        return round(float(np.mean(vs)), 6) if vs else float("nan")

    cl = [float(per_t[p].get("model_clashes", per_t[p].get("clashes", 0)) or 0) for p in pids]
    bd = [float(per_t[p].get("model_bad_bonds", per_t[p].get("bad_bonds", 0)) or 0) for p in pids]
    an = [float(per_t[p].get("model_bad_angles", per_t[p].get("bad_angles", 0)) or 0) for p in pids]
    any_v = sum(1 for a, b, c in zip(cl, bd, an) if (a + b + c) > 0)
    return {
        "n_total": len(pids),
        "n_scored": len(pids),
        "n_ok": sum(1 for p in pids if p in n_ok_set),
        "lddt": _mean("lddt"),
        "lddt_no_stereo": _mean("lddt_no_stereo"),
        "tm_score": _mean("tm_score"),
        "gdt_ts": _mean("gdt_ts"),
        "c3_rmsd": _mean("c3_rmsd"),
        "c4_rmsd": _mean("c4_rmsd"),
        "p_rmsd": _mean("p_rmsd"),
        "all_atom_rmsd": _mean("all_atom_rmsd"),
        "inf_all": _mean("inf_all"),
        "inf_wc": _mean("inf_wc"),
        "inf_nwc": _mean("inf_nwc"),
        "inf_stack": _mean("inf_stack"),
        "viol_any_targets": any_v,
        "viol_clashes_nz": sum(1 for x in cl if x > 0),
        "viol_bad_bonds_nz": sum(1 for x in bd if x > 0),
        "viol_bad_angles_nz": sum(1 for x in an if x > 0),
        "viol_clashes_mean": round(float(np.mean(cl)), 6),
        "viol_bad_bonds_mean": round(float(np.mean(bd)), 6),
        "viol_bad_angles_mean": round(float(np.mean(an)), 6),
        "viol_clashes_med": float(np.median(cl)),
        "viol_bad_bonds_med": float(np.median(bd)),
        "viol_bad_angles_med": float(np.median(an)),
        "mean_sec_ok": mean_sec,
        "mean_sec_all": mean_sec,
    }


def load_stageb_per_target(ds: str, method: str) -> Tuple[Dict[str, Dict], Set[str]]:
    """Load exact per-target OST + INF + ok-set from Stage B outputs."""
    if ds == "test_frozen_67":
        stagea = Path("/workspace/runs/stageA_audit")
        ost_map = {
            "input": stagea / "scores/test67_input.tsv",
            "openmm_v2_raw": stagea / "scores/test67_openmm_v2_raw.tsv",
            "abrefine_2step": stagea / "scores/test67_repro_ep06_2step.tsv",
            "openmm_v2_1step": stagea / "scores/test67_openmm_v2_1step.tsv",
            "qrnas": STAGEB / "test_frozen_67/scores/qrnas.tsv",
            "briq": STAGEB / "test_frozen_67/scores/briq.tsv",
            "rnarefine": STAGEB / "test_frozen_67/scores/rnarefine.tsv",
        }
        sc_tsv = ost_map[method]
    else:
        sc_tsv = STAGEB / ds / "scores" / f"{method}.tsv"

    inf_tsv = STAGEB / ds / "scores" / f"{method}_inf.tsv"
    inf_map = {}
    if inf_tsv.is_file():
        with inf_tsv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                inf_map[r["pid"].upper()] = r
    per_t = load_per_target_combined(sc_tsv, inf_map)

    # Determine ok_set from Stage B method run summaries if present
    ok_set = set(per_t.keys())
    for cand_json in [
        STAGEB / ds / method / "run_summary.json",
        STAGEB / ds / method / "qrnas_summary.json",
        STAGEB / ds / method / "briq_summary.json",
        STAGEB / ds / method / "rnarefine_summary.json",
        STAGEB / ds / method / "relax_summary.json",
    ]:
        if cand_json.is_file():
            obj = json.loads(cand_json.read_text(encoding="utf-8"))
            recs = obj if isinstance(obj, list) else obj.get("targets", obj.get("records", []))
            if recs:
                ok_set = {
                    str(r.get("pid") or r.get("pdb_id") or r.get("target_id") or "").upper()
                    for r in recs
                    if str(r.get("status", "ok")).startswith("ok")
                }
                break
    return per_t, ok_set


def main() -> None:
    STAGEE.mkdir(parents=True, exist_ok=True)
    out_dir = STAGEE / "final_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run locked ABRefine-RNA v2 across all 4 benchmarks
    v2_per: Dict[str, Dict[str, Tuple[Dict[str, Dict], Set[str], float]]] = {}

    # 1a. test_frozen_67
    t67_pids = [r["pdb_id"].upper() for r in csv.DictReader(TEST_MANIFEST.open(encoding="utf-8"), delimiter="\t")]
    t67_nat = {p: (NATIVE_DIR / f"{p.lower()}.cif" if (NATIVE_DIR / f"{p.lower()}.cif").is_file() else NATIVE_DIR / f"{p}.cif") for p in t67_pids}
    v2_per["test_frozen_67"] = {}
    for mname, apply_omm in [("abrefine_v2_2step", False), ("abrefine_v2_2step_omm", True)]:
        cdir, stsv, t_tot, _ = infer_test67_and_score(mname, V2_CKPT, apply_omm=apply_omm, workers=16)
        inf_m = compute_inf_tsv(t67_pids, cdir, t67_nat, out_dir / "inf" / f"test_frozen_67__{mname}_inf.tsv")
        ok_s = set(t67_pids)
        if apply_omm and (cdir / "relax_summary.json").is_file():
            ok_s = {r["pdb_id"].upper() for r in json.loads((cdir / "relax_summary.json").read_text()) if str(r["status"]).startswith("ok")}
        v2_per["test_frozen_67"][mname] = (load_per_target_combined(stsv, inf_m), ok_s, t_tot)

    # 1b. External 3 benchmarks
    ext_subsets: Dict[str, Dict[str, List[str]]] = {}
    for ds in ("foldbench_15", "casp_rna", "rna_puzzles"):
        mf = EXT / ds / "manifest.tsv"
        mrows = list(csv.DictReader(mf.open(encoding="utf-8"), delimiter="\t"))
        pids = [r["target_id"].upper() for r in mrows]
        nat_map = {p: (EXT / ds / "native" / f"{p}.cif") for p in pids}
        subs = {"all": pids}
        if ds == "foldbench_15":
            subs["extra6_not_in_test67"] = [r["target_id"].upper() for r in mrows if str(r["in_test67"]).lower() in ("false", "0")]
            subs["single_chain_10"] = [r["target_id"].upper() for r in mrows if int(r["n_chains"]) == 1]
        else:
            subs["low_homology"] = [r["target_id"].upper() for r in mrows if str(r["is_overlap"]).lower() in ("false", "0")]
        ext_subsets[ds] = subs

        v2_per[ds] = {}
        for mname, apply_omm in [("abrefine_v2_2step", False), ("abrefine_v2_2step_omm", True)]:
            cdir, stsv, t_tot, _ = infer_ext_and_score(ds, mname, V2_CKPT, apply_omm=apply_omm, workers=16)
            inf_m = compute_inf_tsv(pids, cdir, nat_map, out_dir / "inf" / f"{ds}__{mname}_inf.tsv")
            ok_s = set(pids)
            if apply_omm and (cdir / "relax_summary.json").is_file():
                ok_s = {r["pdb_id"].upper() for r in json.loads((cdir / "relax_summary.json").read_text()) if str(r["status"]).startswith("ok")}
            v2_per[ds][mname] = (load_per_target_combined(stsv, inf_m), ok_s, t_tot)

    # 2. Run 3-seed N4 PDB CCD on test_frozen_67 for test-set mean ± std
    seed3_report = {"all67": {"2step": {}, "2step_omm": {}}, "screened64": {"2step": {}, "2step_omm": {}}}
    s64_pids = [p for p in t67_pids if p not in OVERLAP3]
    for sd, ckpt in CCD_CKPTS.items():
        for tag, apply_omm in [("2step", False), ("2step_omm", True)]:
            mname = f"ccd_s{sd}_{tag}"
            cdir, stsv, t_tot, _ = infer_test67_and_score(mname, ckpt, apply_omm=apply_omm, workers=16)
            inf_m = compute_inf_tsv(t67_pids, cdir, t67_nat, out_dir / "inf" / f"test_frozen_67__{mname}_inf.tsv")
            pt = load_per_target_combined(stsv, inf_m)
            ok_s = set(t67_pids)
            seed3_report["all67"][tag][str(sd)] = summarize_subset(pt, t67_pids, ok_s, t_tot)
            seed3_report["screened64"][tag][str(sd)] = summarize_subset(pt, s64_pids, ok_s, t_tot)
    for subk in ("all67", "screened64"):
        for tag in ("2step", "2step_omm"):
            vals = list(seed3_report[subk][tag].values())
            agg = {}
            for k in ("lddt", "lddt_no_stereo", "tm_score", "gdt_ts", "c3_rmsd", "all_atom_rmsd", "inf_all", "viol_any_targets", "mean_sec_ok"):
                arr = [float(v[k]) for v in vals]
                agg[k] = {"mean": round(float(np.mean(arr)), 6), "std": round(float(np.std(arr)), 6)}
            seed3_report[subk][tag]["mean_std"] = agg
    (out_dir / "stageE_3seed_test67.json").write_text(json.dumps(seed3_report, indent=2) + "\n", encoding="utf-8")

    # 3. Merge Stage B summary table + Stage E v2 rows + paired tests vs ALL 7 controls
    stageb_rows = list(csv.DictReader((STAGEB / "final_summary/stageB_master_summary.tsv").open(encoding="utf-8"), delimiter="\t"))
    all_summary_rows = list(stageb_rows)
    all_subsets_map = {
        "test_frozen_67": {"all": t67_pids, "screened64": s64_pids},
        **ext_subsets,
    }
    for ds, sub_dict in all_subsets_map.items():
        for sub_name, pids in sub_dict.items():
            for mname in ("abrefine_v2_2step", "abrefine_v2_2step_omm"):
                pt, ok_s, t_tot = v2_per[ds][mname]
                sm = summarize_subset(pt, pids, ok_s, t_tot)
                all_summary_rows.append({"dataset": ds, "subset": sub_name, "method": mname, **sm})

    with (out_dir / "stageE_master_summary.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stageb_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(all_summary_rows)

    # 4. Paired tests for v2_2step and v2_2step_omm vs all 7 controls across all 4 benchmarks & subsets
    controls = ["input", "openmm_v2_raw", "qrnas", "briq", "rnarefine", "abrefine_2step", "openmm_v2_1step"]
    metrics = [
        ("lddt", True), ("lddt_no_stereo", True), ("tm_score", True),
        ("gdt_ts", True), ("c3_rmsd", False), ("all_atom_rmsd", False), ("inf_all", True),
    ]
    paired_rows = []
    for ds, sub_dict in all_subsets_map.items():
        ctrl_cache = {c: load_stageb_per_target(ds, c) for c in controls}
        for sub_name, pids in sub_dict.items():
            for mname in ("abrefine_v2_2step", "abrefine_v2_2step_omm"):
                m_pt, m_ok, _ = v2_per[ds][mname]
                for cname in controls:
                    c_pt, c_ok = ctrl_cache[cname]
                    scopes = [("all", pids)]
                    both_ok = [p for p in pids if (p in m_ok and p in c_ok)]
                    if len(both_ok) < len(pids) and len(both_ok) >= 4:
                        scopes.append(("paired_success", both_ok))
                    for sc_name, sc_pids in scopes:
                        block = []
                        for col, hb in metrics:
                            vm, vc = [], []
                            for p in sc_pids:
                                a, b = m_pt[p].get(col, ""), c_pt[p].get(col, "")
                                if a in ("", "nan", None) or b in ("", "nan", None):
                                    continue
                                fa, fb = float(a), float(b)
                                if math.isfinite(fa) and math.isfinite(fb):
                                    vm.append(fa)
                                    vc.append(fb)
                            if len(vm) < 4:
                                continue
                            am, ac = np.asarray(vm, dtype=np.float64), np.asarray(vc, dtype=np.float64)
                            diffs = (am - ac) if hb else (ac - am)
                            st = summarize_paired_diffs(diffs, seed=42)
                            block.append({
                                "dataset": ds, "subset": sub_name, "scope": sc_name,
                                "method": mname, "control": cname, "metric": col,
                                "method_mean": round(float(am.mean()), 6),
                                "control_mean": round(float(ac.mean()), 6),
                                **st,
                            })
                        if block:
                            apply_holm(block, p_key="p", out_key="holm")
                            paired_rows.extend(block)

    with (out_dir / "stageE_master_paired.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(paired_rows)

    # 5. Per-target <2 A high-quality subset table on test_frozen_67 (12-18 Audit item!)
    in_pt, _ = load_stageb_per_target("test_frozen_67", "input")
    omm_pt, _ = load_stageb_per_target("test_frozen_67", "openmm_v2_raw")
    v1_pt, _ = load_stageb_per_target("test_frozen_67", "openmm_v2_1step")
    v2p_pt = v2_per["test_frozen_67"]["abrefine_v2_2step"][0]
    v2h_pt = v2_per["test_frozen_67"]["abrefine_v2_2step_omm"][0]
    lt2_rows = []
    for p in sorted(t67_pids):
        in_aa = float(in_pt[p]["all_atom_rmsd"])
        if in_aa < 2.0:
            lt2_rows.append({
                "pdb_id": p,
                "length": in_pt[p]["length"],
                "in_lddt": round(float(in_pt[p]["lddt"]), 4),
                "omm_lddt": round(float(omm_pt[p]["lddt"]), 4),
                "v1_hyb_lddt": round(float(v1_pt[p]["lddt"]), 4),
                "v2_2s_lddt": round(float(v2p_pt[p]["lddt"]), 4),
                "v2_hyb_lddt": round(float(v2h_pt[p]["lddt"]), 4),
                "in_aa_rmsd": round(in_aa, 4),
                "omm_aa_rmsd": round(float(omm_pt[p]["all_atom_rmsd"]), 4),
                "v2_2s_aa_rmsd": round(float(v2p_pt[p]["all_atom_rmsd"]), 4),
                "v2_hyb_aa_rmsd": round(float(v2h_pt[p]["all_atom_rmsd"]), 4),
                "d_v2_hyb_lddt": round(float(v2h_pt[p]["lddt"]) - float(in_pt[p]["lddt"]), 4),
                "d_v2_hyb_aa": round(in_aa - float(v2h_pt[p]["all_atom_rmsd"]), 4),
            })
    if lt2_rows:
        with (out_dir / "stageE_lt2A_targets.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lt2_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(lt2_rows)

    print(f"STAGE E FINAL EVAL COMPLETE: {len(all_summary_rows)} summary rows, {len(paired_rows)} paired tests, {len(lt2_rows)} <2A targets -> {out_dir}")


if __name__ == "__main__":
    main()
