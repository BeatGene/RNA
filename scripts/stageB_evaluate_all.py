#!/usr/bin/env python3
"""Stage B unified evaluator: OST 2.8.0 + INF (rna_interactions) + exact paired stats across all 4 benchmarks.

Benchmarks:
  1. test_frozen_67 (+ screened64)  [PT-numbering OST 2.8.0]
  2. foldbench_15 (+ extra6 not in test67)  [OST 2.8.0 multi-chain joint]
  3. rna_puzzles (15 total, 5 low_homology) [OST 2.8.0]
  4. casp_rna (18 total, 15 low_homology)   [OST 2.8.0]

Methods compared head-to-head on identical inputs:
  - input (Raw upstream prediction)
  - openmm_v2_raw (OpenMM Amber OL3 v2)
  - qrnas (QRNAS 500 steps)
  - briq (RNA-BRiQ MC refinement)
  - rnarefine (RNArefine 2026 MC + L-BFGS)
  - abrefine_1step (ABRefine-RNA 1-step)
  - abrefine_2step (ABRefine-RNA 2-step damped)
  - openmm_v2_1step (ABRefine-RNA 1-step + OpenMM v2 hybrid)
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
STAGEA = Path(os.environ.get("ABREFINE_STAGEA_ROOT", "/workspace/runs/stageA_audit"))
STAGEB = Path(os.environ.get("ABREFINE_STAGEB_ROOT", "/workspace/runs/stageB_bench"))
EXT = Path(os.environ.get("ABREFINE_EXT_OUT_ROOT", "/data/external_benchmarks"))
OUT = STAGEB / "final_summary"


def _eval_inf_one(task: Tuple[str, str, str]) -> Dict:
    pid, pred_s, nat_s = task
    try:
        res = evaluate_pair_cif(Path(pred_s), Path(nat_s))
        return {"pid": pid, **res, "inf_error": ""}
    except Exception as exc:
        return {"pid": pid, "inf_error": f"{type(exc).__name__}:{str(exc)[:120]}"}


def compute_inf_tsv(pids: List[str], pred_map: Dict[str, Path], nat_map: Dict[str, Path], out_tsv: Path, workers: int = 16) -> Dict[str, Dict]:
    if out_tsv.is_file():
        with out_tsv.open(encoding="utf-8", newline="") as f:
            rows = {r["pid"].upper(): r for r in csv.DictReader(f, delimiter="\t")}
            if len(rows) >= len(pids):
                return rows
    tasks = [(pid, str(pred_map[pid]), str(nat_map[pid])) for pid in pids if pid in pred_map and pid in nat_map]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_eval_inf_one, t) for t in tasks]):
            results.append(fut.result())
    results.sort(key=lambda r: r["pid"])
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    if results:
        fields = list(dict.fromkeys([k for r in results for k in r.keys()]))
        with out_tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
    return {r["pid"].upper(): r for r in results}


def load_status_and_runtime(ds: str, method: str) -> Tuple[Dict[str, bool], Dict[str, float], Dict]:
    """Return (ok_map[pid]->bool, sec_map[pid]->float, meta_dict)."""
    ok_map: Dict[str, bool] = {}
    sec_map: Dict[str, float] = {}
    meta: Dict = {"n_ok": None, "n_total": None, "mean_sec_ok": None, "mean_sec_all": None}

    if method == "input":
        return ok_map, sec_map, meta

    if ds == "test_frozen_67":
        if method == "openmm_v2_raw":
            p = STAGEA / "test67_openmm_v2_raw/relax_summary.json"
        elif method == "openmm_v2_1step":
            p = STAGEA / "test67_openmm_v2_ep06_1step/relax_summary.json"
            p_nn = STAGEA / "test67_repro_ep06_1step/infer_per_target.tsv"
            nn_sec = {r["pdb_id"].upper(): float(r["e2e_sec"]) for r in csv.DictReader(p_nn.open(), delimiter="\t")}
            arr = json.loads(p.read_text())
            for r in arr:
                pid = r["pdb_id"].upper()
                ok_map[pid] = str(r["status"]).startswith("ok")
                sec_map[pid] = float(r["elapsed_sec"]) + nn_sec.get(pid, 0.0)
            return ok_map, sec_map, _summarize_rt(ok_map, sec_map)
        elif method == "abrefine_1step":
            p = STAGEA / "test67_repro_ep06_1step/infer_per_target.tsv"
            for r in csv.DictReader(p.open(), delimiter="\t"):
                pid = r["pdb_id"].upper()
                ok_map[pid] = True
                sec_map[pid] = float(r["e2e_sec"])
            return ok_map, sec_map, _summarize_rt(ok_map, sec_map)
        elif method == "abrefine_2step":
            p = STAGEA / "test67_repro_ep06_2step/infer_per_target.tsv"
            for r in csv.DictReader(p.open(), delimiter="\t"):
                pid = r["pdb_id"].upper()
                ok_map[pid] = True
                sec_map[pid] = float(r["e2e_sec"])
            return ok_map, sec_map, _summarize_rt(ok_map, sec_map)
        elif method == "qrnas":
            p = STAGEB / "test_frozen_67/qrnas/relax_summary.json"
        elif method == "briq":
            p = STAGEB / "test_frozen_67/briq/briq_runtime.tsv"
        elif method == "rnarefine":
            p = STAGEB / "test_frozen_67/rnarefine/rnarefine_runtime.tsv"
        else:
            return ok_map, sec_map, meta
    else:
        base = STAGEB / ds
        if method in ("abrefine_1step", "abrefine_2step"):
            p = base / method / "infer_summary.json"
            if p.is_file():
                d = json.loads(p.read_text())
                for r in d.get("targets", []):
                    pid = r["pdb_id"].upper()
                    ok_map[pid] = True
                    sec_map[pid] = float(r.get("e2e_sec", r.get("elapsed_sec", 0.0)))
                return ok_map, sec_map, _summarize_rt(ok_map, sec_map)
            return ok_map, sec_map, meta
        elif method == "openmm_v2_raw":
            p = base / "openmm_v2_raw/relax_summary.json"
        elif method == "openmm_v2_1step":
            p = base / "openmm_v2_1step/relax_summary.json"
            p_nn = base / "abrefine_1step/infer_summary.json"
            nn_sec = {}
            if p_nn.is_file():
                for r in json.loads(p_nn.read_text()).get("targets", []):
                    nn_sec[r["pdb_id"].upper()] = float(r.get("e2e_sec", r.get("elapsed_sec", 0.0)))
            if p.is_file():
                for r in json.loads(p.read_text()):
                    pid = r["pdb_id"].upper()
                    ok_map[pid] = str(r["status"]).startswith("ok")
                    sec_map[pid] = float(r["elapsed_sec"]) + nn_sec.get(pid, 0.0)
                return ok_map, sec_map, _summarize_rt(ok_map, sec_map)
            return ok_map, sec_map, meta
        elif method == "qrnas":
            p = base / "qrnas/relax_summary.json"
        elif method == "briq":
            p = base / "briq/briq_runtime.tsv"
        elif method == "rnarefine":
            p = base / "rnarefine/rnarefine_runtime.tsv"
        else:
            return ok_map, sec_map, meta

    if not p.is_file():
        return ok_map, sec_map, meta
    if p.suffix == ".json":
        for r in json.loads(p.read_text()):
            pid = r["pdb_id"].upper()
            st = str(r.get("status", ""))
            ok_map[pid] = st == "ok" or st.startswith("ok_")
            sec_map[pid] = float(r.get("elapsed_sec", 0.0))
    else:
        for r in csv.DictReader(p.open(encoding="utf-8"), delimiter="\t"):
            pid = r["pdb_id"].upper()
            st = str(r.get("status", ""))
            ok_map[pid] = st == "ok" or st.startswith("ok_")
            sec_map[pid] = float(r.get("elapsed_sec", 0.0))
    return ok_map, sec_map, _summarize_rt(ok_map, sec_map)


def _summarize_rt(ok_map: Dict[str, bool], sec_map: Dict[str, float]) -> Dict:
    n_tot = len(ok_map)
    ok_secs = [sec_map[k] for k, v in ok_map.items() if v and k in sec_map]
    all_secs = [sec_map[k] for k in ok_map if k in sec_map]
    return {
        "n_ok": sum(1 for v in ok_map.values() if v),
        "n_total": n_tot,
        "mean_sec_ok": round(float(np.mean(ok_secs)), 3) if ok_secs else None,
        "mean_sec_all": round(float(np.mean(all_secs)), 3) if all_secs else None,
    }


def ensure_ost_scores(ds: str, method: str, pred_dir: Path, nat_dir: Path, manifest: Path) -> Optional[Path]:
    if ds == "test_frozen_67":
        # Reuse Stage A scores for input/abrefine/openmm_v2, score qrnas/briq/rnarefine with pt_rescore.py
        stageA_map = {
            "input": STAGEA / "scores/test67_input.tsv",
            "abrefine_1step": STAGEA / "scores/test67_repro_ep06_1step.tsv",
            "abrefine_2step": STAGEA / "scores/test67_repro_ep06_2step.tsv",
            "openmm_v2_raw": STAGEA / "scores/test67_openmm_v2_raw.tsv",
            "openmm_v2_1step": STAGEA / "scores/test67_openmm_v2_1step.tsv",
        }
        if method in stageA_map and stageA_map[method].is_file():
            return stageA_map[method]
        out_tsv = STAGEB / ds / "scores" / f"{method}.tsv"
        if not pred_dir.is_dir() or len(list(pred_dir.glob("*.cif"))) == 0:
            return None
        if not out_tsv.is_file():
            cmd = [
                str(OST_PY), "abrefine_rna/evaluation/pt_rescore.py", "score-pt",
                "--pt-index-json", str(STAGEA / "indices/test_frozen_67.json"),
                "--native-dir", str(RO / "pdb_data"),
                "--pred-dir", str(pred_dir),
                "--method-name", method,
                "--output-tsv", str(out_tsv),
                "--workers", "16",
            ]
            subprocess.run(cmd, check=True)
        return out_tsv
    else:
        out_tsv = STAGEB / ds / "scores" / f"{method}.tsv"
        if not pred_dir.is_dir() or len(list(pred_dir.glob("*.cif"))) == 0:
            return None
        if not out_tsv.is_file():
            cmd = [
                str(OST_PY), "abrefine_rna/evaluation/external_eval.py",
                "--manifest", str(manifest),
                "--pred-dir", str(pred_dir),
                "--native-dir", str(nat_dir),
                "--method-name", method,
                "--output-tsv", str(out_tsv),
                "--workers", "16",
            ]
            subprocess.run(cmd, check=True)
        return out_tsv


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = {
        "test_frozen_67": {
            "manifest": RO / "data_manifests/test_frozen.tsv",
            "nat_dir": RO / "pdb_data",
            "pred_dirs": {
                "input": STAGEA / "test67_raw_cifs",
                "openmm_v2_raw": STAGEA / "test67_openmm_v2_raw",
                "qrnas": STAGEB / "test_frozen_67/qrnas",
                "briq": STAGEB / "test_frozen_67/briq",
                "rnarefine": STAGEB / "test_frozen_67/rnarefine",
                "abrefine_1step": STAGEA / "test67_repro_ep06_1step",
                "abrefine_2step": STAGEA / "test67_repro_ep06_2step",
                "openmm_v2_1step": STAGEA / "test67_openmm_v2_ep06_1step",
            },
        },
    }
    for ds in ("foldbench_15", "rna_puzzles", "casp_rna"):
        datasets[ds] = {
            "manifest": EXT / ds / "manifest.tsv",
            "nat_dir": EXT / ds / "native",
            "pred_dirs": {
                "input": EXT / ds / "pred",
                "openmm_v2_raw": STAGEB / ds / "openmm_v2_raw",
                "qrnas": STAGEB / ds / "qrnas",
                "briq": STAGEB / ds / "briq",
                "rnarefine": STAGEB / ds / "rnarefine",
                "abrefine_1step": STAGEB / ds / "abrefine_1step",
                "abrefine_2step": STAGEB / ds / "abrefine_2step",
                "openmm_v2_1step": STAGEB / ds / "openmm_v2_1step",
            },
        }

    master_summary = []
    master_paired = []

    for ds, cfg in datasets.items():
        print(f"\n================ {ds.upper()} ================", flush=True)
        rows = list(csv.DictReader(cfg["manifest"].open(encoding="utf-8"), delimiter="\t"))
        id_col = "target_id" if "target_id" in rows[0] else "pdb_id"
        all_pids = sorted([r[id_col].upper() for r in rows])

        # Build subsets strictly per 0.2 Principle 5
        subsets: List[Tuple[str, List[str]]] = [("all", all_pids)]
        if ds == "test_frozen_67":
            subsets.append(("screened64", sorted(set(all_pids) - {"9C6J", "9QTJ", "9G4I"})))
        elif ds == "foldbench_15":
            extra6 = sorted([r[id_col].upper() for r in rows if r.get("in_test67", "").lower() == "false"])
            subsets.append(("extra6_not_in_test67", extra6))
            single10 = sorted([r[id_col].upper() for r in rows if int(r.get("n_chains", 1)) == 1])
            subsets.append(("single_chain_10", single10))
        else:
            low_hom = sorted([r[id_col].upper() for r in rows if r.get("is_overlap", "").lower() == "false"])
            subsets.append(("low_homology", low_hom))

        nat_map = {}
        for pid in all_pids:
            c1 = cfg["nat_dir"] / f"{pid}.cif"
            c2 = cfg["nat_dir"] / f"{pid.lower()}.cif"
            nat_map[pid] = c1 if c1.is_file() else c2

        method_scores: Dict[str, Dict[str, Dict]] = {}
        method_inf: Dict[str, Dict[str, Dict]] = {}
        method_ok: Dict[str, Dict[str, bool]] = {}
        method_rt: Dict[str, Dict] = {}

        for m, pdir in cfg["pred_dirs"].items():
            tsv = ensure_ost_scores(ds, m, pdir, cfg["nat_dir"], cfg["manifest"])
            if tsv is None or not tsv.is_file():
                print(f"  [SKIP] {m}: not ready yet", flush=True)
                continue
            with tsv.open(encoding="utf-8", newline="") as f:
                smap = {r["pid"].upper(): r for r in csv.DictReader(f, delimiter="\t") if not r.get("error")}
            method_scores[m] = smap

            pred_map = {}
            for pid in all_pids:
                c1 = pdir / f"{pid}.cif"
                c2 = pdir / f"{pid.lower()}.cif"
                if c1.is_file():
                    pred_map[pid] = c1
                elif c2.is_file():
                    pred_map[pid] = c2
            inf_tsv = STAGEB / ds / "scores" / f"{m}_inf.tsv"
            method_inf[m] = compute_inf_tsv(all_pids, pred_map, nat_map, inf_tsv, workers=16)

            ok_m, _, rt_meta = load_status_and_runtime(ds, m)
            method_ok[m] = ok_m
            method_rt[m] = rt_meta

            for sub_name, sub_pids in subsets:
                scored_pids = [p for p in sub_pids if p in smap]
                if not scored_pids:
                    continue
                def _mn(d_src, k):
                    vs = [float(d_src[p][k]) for p in scored_pids if p in d_src and d_src[p].get(k) not in (None, "", "nan") and math.isfinite(float(d_src[p][k]))]
                    return round(float(np.mean(vs)), 6) if vs else None
                def _med(d_src, k):
                    vs = [float(d_src[p][k]) for p in scored_pids if p in d_src and d_src[p].get(k) not in (None, "", "nan") and math.isfinite(float(d_src[p][k]))]
                    return round(float(np.median(vs)), 4) if vs else None
                def _nz(k):
                    return sum(1 for p in scored_pids if int(smap[p].get(k, 0)) > 0)

                n_ok_sub = sum(1 for p in scored_pids if ok_m.get(p, True)) if ok_m else len(scored_pids)
                rec = {
                    "dataset": ds,
                    "subset": sub_name,
                    "method": m,
                    "n_total": len(sub_pids),
                    "n_scored": len(scored_pids),
                    "n_ok": n_ok_sub,
                    "lddt": _mn(smap, "lddt"),
                    "lddt_no_stereo": _mn(smap, "lddt_no_stereo"),
                    "tm_score": _mn(smap, "tm_score"),
                    "gdt_ts": _mn(smap, "gdt_ts"),
                    "c3_rmsd": _mn(smap, "c3_rmsd"),
                    "c4_rmsd": _mn(smap, "c4_rmsd"),
                    "p_rmsd": _mn(smap, "p_rmsd"),
                    "all_atom_rmsd": _mn(smap, "all_atom_rmsd"),
                    "inf_all": _mn(method_inf[m], "inf_all"),
                    "inf_wc": _mn(method_inf[m], "inf_wc"),
                    "inf_nwc": _mn(method_inf[m], "inf_nwc"),
                    "inf_stack": _mn(method_inf[m], "inf_stack"),
                    "viol_any_targets": _nz("has_any_violation"),
                    "viol_clashes_nz": _nz("model_clashes"),
                    "viol_bad_bonds_nz": _nz("model_bad_bonds"),
                    "viol_bad_angles_nz": _nz("model_bad_angles"),
                    "viol_clashes_mean": _mn(smap, "model_clashes"),
                    "viol_bad_bonds_mean": _mn(smap, "model_bad_bonds"),
                    "viol_bad_angles_mean": _mn(smap, "model_bad_angles"),
                    "viol_clashes_med": _med(smap, "model_clashes"),
                    "viol_bad_bonds_med": _med(smap, "model_bad_bonds"),
                    "viol_bad_angles_med": _med(smap, "model_bad_angles"),
                    "mean_sec_ok": rt_meta.get("mean_sec_ok"),
                    "mean_sec_all": rt_meta.get("mean_sec_all"),
                }
                master_summary.append(rec)
                if sub_name == "all":
                    print(
                        f"  {m:16s} | ok={n_ok_sub:2d}/{len(sub_pids):2d} | lDDT={rec['lddt']:.4f} | "
                        f"C3={rec['c3_rmsd']:.4f} | AA={rec['all_atom_rmsd']:.4f} | "
                        f"INF={rec['inf_all'] or 0:.4f} | viol={rec['viol_any_targets']:2d}/{len(scored_pids)} "
                        f"({rec['viol_clashes_nz']}/{rec['viol_bad_bonds_nz']}/{rec['viol_bad_angles_nz']}) | "
                        f"t_ok={rec['mean_sec_ok']}s",
                        flush=True,
                    )

        # Paired statistical tests: ABRefine (2-step, 1-step+OpenMM v2) vs each baseline (input, openmm_v2_raw, qrnas, briq, rnarefine)
        our_models = [m for m in ("abrefine_2step", "openmm_v2_1step") if m in method_scores]
        controls = [c for c in ("input", "openmm_v2_raw", "qrnas", "briq", "rnarefine") if c in method_scores]
        metrics_cmp = ["lddt", "lddt_no_stereo", "tm_score", "gdt_ts", "c3_rmsd", "all_atom_rmsd", "inf_all"]

        for sub_name, sub_pids in subsets:
            for om in our_models:
                for ct in controls:
                    for scope in ("all", "paired_success"):
                        pids_use = [p for p in sub_pids if p in method_scores[om] and p in method_scores[ct]]
                        if scope == "paired_success":
                            ok_om = method_ok.get(om, {})
                            ok_ct = method_ok.get(ct, {})
                            pids_use = [p for p in pids_use if ok_om.get(p, True) and ok_ct.get(p, True)]
                            # Avoid redundant row if paired_success == all
                            if len(pids_use) == len([p for p in sub_pids if p in method_scores[om] and p in method_scores[ct]]):
                                continue
                        if len(pids_use) < 3:
                            continue
                        block = []
                        for met in metrics_cmp:
                            if met == "inf_all":
                                pairs = [
                                    (float(method_inf[om][p][met]), float(method_inf[ct][p][met]))
                                    for p in pids_use
                                    if p in method_inf[om] and p in method_inf[ct]
                                    and method_inf[om][p].get(met) not in (None, "", "nan")
                                    and method_inf[ct][p].get(met) not in (None, "", "nan")
                                    and math.isfinite(float(method_inf[om][p][met]))
                                    and math.isfinite(float(method_inf[ct][p][met]))
                                ]
                                if len(pairs) < 3:
                                    continue
                                x = np.array([a for a, _ in pairs], dtype=np.float64)
                                y = np.array([b for _, b in pairs], dtype=np.float64)
                            else:
                                x = np.array([float(method_scores[om][p][met]) for p in pids_use], dtype=np.float64)
                                y = np.array([float(method_scores[ct][p][met]) for p in pids_use], dtype=np.float64)
                            d = (x - y) * (-1.0 if "rmsd" in met else 1.0)
                            st = summarize_paired_diffs(d)
                            block.append({
                                "dataset": ds, "subset": sub_name, "scope": scope,
                                "method": om, "control": ct, "metric": met,
                                "method_mean": round(float(x.mean()), 6),
                                "control_mean": round(float(y.mean()), 6),
                                **st,
                            })
                        if block:
                            apply_holm(block, p_key="p", out_key="holm")
                            master_paired.extend(block)

    (OUT / "stageB_master_summary.json").write_text(json.dumps(master_summary, indent=2) + "\n", encoding="utf-8")
    if master_summary:
        with (OUT / "stageB_master_summary.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(master_summary[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(master_summary)
    if master_paired:
        with (OUT / "stageB_master_paired.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(master_paired[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(master_paired)
    print(f"\nSAVED Stage B master tables -> {OUT} ({len(master_summary)} summary rows, {len(master_paired)} paired rows)", flush=True)


if __name__ == "__main__":
    main()
