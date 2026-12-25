#!/usr/bin/env python3
"""Stage C unified audited evaluation strictly on val_clean (n=69) — ZERO test_frozen peeking!

Evaluates any list of Stage C checkpoints (CCD 3-seed, N5 hierarchical, N6 base-inter, N8 OT-CFM,
joint candidates) across 1-step, damped 2-step, 1-step + OpenMM v2, and OT-CFM ODE NFE=1/2/4/8,
using audited .pt-numbering OST 2.8.0 + INF_all/WC/NWC/STACK + exact Wilcoxon/Holm/Bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from abrefine_rna.evaluation.pt_rescore import apply_holm, summarize_paired_diffs
from abrefine_rna.evaluation.rna_interactions import evaluate_pair_cif

RO = Path(os.environ.get("ABREFINE_RO_ROOT", "/data/ro"))
OST_PY = Path(os.environ.get("OST_PYTHON", str(RO / "miniconda3/envs/foldbench/bin/python")))
VAL_MANIFEST = Path(os.environ.get("ABREFINE_VAL_MANIFEST", str(RO / "data_manifests/val_clean.tsv")))
VAL_PT_DIR = Path(os.environ.get("ABREFINE_VAL_PT_DIR", str(RO / "Data_PT_V2/val")))
VAL_PT_INDEX = Path(os.environ.get("ABREFINE_VAL_PT_INDEX", "/workspace/runs/stageA_audit/indices/val_clean_69.json"))
NATIVE_DIR = Path(os.environ.get("ABREFINE_NATIVE_DIR", str(RO / "pdb_data")))
VAL_RAW_CIF_DIR = Path("/workspace/runs/stageC/val69_raw_cifs")
VAL_OMM_RAW_DIR = Path("/workspace/runs/stageC/val69_openmm_v2_raw")
OUT_ROOT = Path("/workspace/runs/stageC/val69_eval")


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None) -> None:
    full_env = os.environ.copy()
    full_env.setdefault("PYTHONPATH", "/workspace/RNA")
    full_env.setdefault("ABREFINE_DATA_V2_ROOT", str(RO / "Data_V2"))
    full_env.setdefault("ABREFINE_NATIVE_ROOT", str(NATIVE_DIR))
    if env:
        full_env.update(env)
    subprocess.run(cmd, check=True, env=full_env)


def load_val_pids_and_pts() -> Tuple[List[str], Dict[str, Path]]:
    pids = []
    pt_map = {}
    with VAL_MANIFEST.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = r["pdb_id"].upper()
            seed = int(r["protenix_seed"])
            samp = int(r["protenix_sample"])
            p = VAL_PT_DIR / pid.lower() / f"seed_{seed}" / f"sample_{samp}.pt"
            if not p.is_file():
                p = VAL_PT_DIR / pid / f"seed_{seed}" / f"sample_{samp}.pt"
            pids.append(pid)
            pt_map[pid] = p
    return pids, pt_map


def ensure_val_raw_and_openmm(gpu_id: int = 0) -> None:
    pids, pt_map = load_val_pids_and_pts()
    if not (VAL_RAW_CIF_DIR / f"{pids[-1]}.cif").is_file():
        VAL_RAW_CIF_DIR.mkdir(parents=True, exist_ok=True)
        from abrefine_rna.scripts.export_cif import write_refined_cif
        import torch
        for pid in pids:
            out_c = VAL_RAW_CIF_DIR / f"{pid}.cif"
            if out_c.is_file():
                continue
            d = torch.load(pt_map[pid], map_location="cpu", weights_only=True)
            write_refined_cif(pt_map[pid], d["pos_pred"].float(), out_c)
    if not (VAL_OMM_RAW_DIR / "relax_summary.json").is_file():
        run_cmd(
            [
                "/usr/local/bin/openmm-python",
                "/workspace/RNA/abrefine_rna/scripts/openmm_short_relax_v2.py",
                "--input-dir", str(VAL_RAW_CIF_DIR),
                "--output-dir", str(VAL_OMM_RAW_DIR),
                "--platform", "CUDA",
                "--max-iterations", "80",
                "--k-restraint", "500.0",
            ],
            env={"CUDA_VISIBLE_DEVICES": str(gpu_id)},
        )


def _eval_inf_one(task: Tuple[str, str, str]) -> Dict:
    pid, pred_s, nat_s = task
    try:
        res = evaluate_pair_cif(Path(pred_s), Path(nat_s))
        return {"pid": pid, **res, "inf_error": ""}
    except Exception as exc:
        return {"pid": pid, "inf_error": f"{type(exc).__name__}:{str(exc)[:100]}"}


def score_cif_dir(name: str, cif_dir: Path, eval_dir: Path, workers: int = 16) -> Tuple[Dict, Dict[str, Dict]]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    pt_tsv = eval_dir / f"{name}_pt_scores.tsv"
    pt_json = pt_tsv.with_suffix(".summary.json")
    if not pt_json.is_file():
        run_cmd([
            str(OST_PY),
            "/workspace/RNA/abrefine_rna/evaluation/pt_rescore.py",
            "score-pt",
            "--pt-index-json", str(VAL_PT_INDEX),
            "--native-dir", str(NATIVE_DIR),
            "--pred-dir", str(cif_dir),
            "--method-name", name,
            "--output-tsv", str(pt_tsv),
            "--workers", str(workers),
        ])
    summ = json.loads(pt_json.read_text(encoding="utf-8"))
    per_target: Dict[str, Dict] = {}
    with pt_tsv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = (r.get("pdb_id") or r.get("pid") or "").upper()
            per_target[pid] = {k: v for k, v in r.items()}

    # INF evaluation
    inf_tsv = eval_dir / f"{name}_inf.tsv"
    if not inf_tsv.is_file():
        pids = sorted(per_target.keys())
        tasks = []
        for pid in pids:
            pc = cif_dir / f"{pid}.cif"
            nc = NATIVE_DIR / f"{pid.lower()}.cif"
            if not nc.is_file():
                nc = NATIVE_DIR / f"{pid}.cif"
            tasks.append((pid, str(pc), str(nc)))
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_inf_one, t) for t in tasks]
            for fut in as_completed(futs):
                rows.append(fut.result())
        rows.sort(key=lambda x: x["pid"])
        fnames = sorted({k for r in rows for k in r.keys()})
        with inf_tsv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    inf_all, inf_wc, inf_nwc, inf_st = [], [], [], []
    with inf_tsv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = r["pid"].upper()
            for k, arr in (("inf_all", inf_all), ("inf_wc", inf_wc), ("inf_nwc", inf_nwc), ("inf_stack", inf_st)):
                v = r.get(k, "")
                if v not in ("", "nan", "None"):
                    fv = float(v)
                    if math.isfinite(fv):
                        arr.append(fv)
                        per_target[pid][k] = fv
    summ["inf_all_mean"] = round(float(np.mean(inf_all)), 6) if inf_all else float("nan")
    summ["inf_wc_mean"] = round(float(np.mean(inf_wc)), 6) if inf_wc else float("nan")
    summ["inf_nwc_mean"] = round(float(np.mean(inf_nwc)), 6) if inf_nwc else float("nan")
    summ["inf_stack_mean"] = round(float(np.mean(inf_st)), 6) if inf_st else float("nan")
    return summ, per_target


def ensure_infer(
    name: str,
    ckpt: Path,
    mode: str,
    out_dir: Path,
    gpu_id: int = 0,
) -> Path:
    if mode.endswith("+omm"):
        base_mode = mode[:-4]
        base_dir = out_dir.parent / (name[:-4] if name.endswith("_omm") else f"{name}_preomm")
        ensure_infer(name.replace("_omm", ""), ckpt, base_mode, base_dir, gpu_id=gpu_id)
        if not (out_dir / "relax_summary.json").is_file():
            run_cmd(
                [
                    "/usr/local/bin/openmm-python",
                    "/workspace/RNA/abrefine_rna/scripts/openmm_short_relax_v2.py",
                    "--input-dir", str(base_dir),
                    "--output-dir", str(out_dir),
                    "--platform", "CUDA",
                    "--max-iterations", "80",
                    "--k-restraint", "500.0",
                ],
                env={"CUDA_VISIBLE_DEVICES": str(gpu_id)},
            )
        return out_dir

    if (out_dir / "infer_summary.json").is_file():
        return out_dir

    cmd = [
        "python",
        "/workspace/RNA/abrefine_rna/scripts/infer_iterative.py",
        "--checkpoint", str(ckpt),
        "--manifest", str(VAL_MANIFEST),
        "--data-pt-dir", str(VAL_PT_DIR),
        "--output-dir", str(out_dir),
    ]
    if mode == "1step":
        cmd += ["--step-scales", "1.0"]
    elif mode == "2step":
        cmd += ["--step-scales", "1.0,0.5"]
    elif mode.startswith("otcfm_"):
        # format: otcfm_euler_4 or otcfm_heun_4
        _, solver, nfe_s = mode.split("_")
        cmd += ["--ot-cfm-solver", solver, "--ot-cfm-nfe", nfe_s]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    run_cmd(cmd, env={"CUDA_VISIBLE_DEVICES": str(gpu_id)})
    return out_dir


def read_timing(cif_dir: Path, pre_dir: Optional[Path] = None) -> float:
    t = 0.0
    if (cif_dir / "infer_summary.json").is_file():
        d = json.loads((cif_dir / "infer_summary.json").read_text(encoding="utf-8"))
        t += float(d.get("mean_e2e_sec_per_rna", 0.0))
    if (cif_dir / "relax_summary.json").is_file():
        arr = json.loads((cif_dir / "relax_summary.json").read_text(encoding="utf-8"))
        if arr:
            t += float(np.mean([float(r.get("elapsed_sec", 0.0)) for r in arr]))
        if pre_dir is not None and (pre_dir / "infer_summary.json").is_file():
            d2 = json.loads((pre_dir / "infer_summary.json").read_text(encoding="utf-8"))
            t += float(d2.get("mean_e2e_sec_per_rna", 0.0))
    return round(t, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C unified audited val_clean(69) evaluation.")
    parser.add_argument("--spec-json", type=Path, required=True, help="JSON list of {name, ckpt, mode}")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ensure_val_raw_and_openmm(gpu_id=args.gpu_id)

    all_summaries: Dict[str, Dict] = {}
    all_per: Dict[str, Dict[str, Dict]] = {}

    # Always score baselines
    for bname, bdir in [("val_input", VAL_RAW_CIF_DIR), ("val_openmm_v2_raw", VAL_OMM_RAW_DIR)]:
        s, pt = score_cif_dir(bname, bdir, OUT_ROOT / "scores" / bname, workers=args.workers)
        s["e2e_sec"] = 0.0 if bname == "val_input" else read_timing(bdir)
        all_summaries[bname] = s
        all_per[bname] = pt

    specs = json.loads(args.spec_json.read_text(encoding="utf-8"))
    for sp in specs:
        name = sp["name"]
        ckpt = Path(sp["ckpt"])
        mode = sp["mode"]
        cif_dir = OUT_ROOT / "cifs" / name
        ensure_infer(name, ckpt, mode, cif_dir, gpu_id=args.gpu_id)
        s, pt = score_cif_dir(name, cif_dir, OUT_ROOT / "scores" / name, workers=args.workers)
        pre_dir = (OUT_ROOT / "cifs" / name.replace("_omm", "")) if mode.endswith("+omm") else None
        s["e2e_sec"] = read_timing(cif_dir, pre_dir=pre_dir)
        s["ckpt"] = str(ckpt)
        s["mode"] = mode
        all_summaries[name] = s
        all_per[name] = pt

    # Compute composite score relative to val_input: lddt + 0.05 * (in_c3 - out_c3)
    in_c3 = float(all_summaries["val_input"]["c3_rmsd_mean"])
    for k, s in all_summaries.items():
        dc3 = in_c3 - float(s["c3_rmsd_mean"])
        s["delta_c3_vs_input"] = round(dc3, 6)
        s["composite_score"] = round(float(s["lddt_mean"]) + 0.05 * dc3, 6)

    # Write summary TSV & JSON
    cols = [
        "method", "mode", "lddt_mean", "lddt_no_stereo_mean", "tm_score_mean", "gdt_ts_mean",
        "c3_rmsd_mean", "delta_c3_vs_input", "all_atom_rmsd_mean", "inf_all_mean", "inf_wc_mean",
        "inf_stack_mean", "viol_any_targets", "viol_clashes_nz_targets", "viol_bad_bonds_nz_targets",
        "viol_bad_angles_nz_targets", "e2e_sec", "composite_score",
    ]
    with (OUT_ROOT / "stageC_val69_summary.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for k, s in all_summaries.items():
            row = {"method": k}
            for c in cols[1:]:
                row[c] = s.get(c, "")
            w.writerow(row)
    (OUT_ROOT / "stageC_val69_summary.json").write_text(json.dumps(all_summaries, indent=2) + "\n", encoding="utf-8")

    # Paired stats vs val_input, val_openmm_v2_raw, hist_ep06, and ccd_seed42
    metrics = [
        ("lddt", True),
        ("lddt_no_stereo", True),
        ("tm_score", True),
        ("gdt_ts", True),
        ("c3_rmsd", False),
        ("all_atom_rmsd", False),
        ("inf_all", True),
    ]
    controls = ["val_input", "val_openmm_v2_raw"]
    for cname in ("hist_ep06_1step", "hist_ep06_2step", "hist_ep06_1step_omm", "ccd_s42_1step", "ccd_s42_2step", "ccd_s42_1step_omm"):
        if cname in all_per:
            controls.append(cname)

    paired_rows = []
    for m in all_per:
        if m in ("val_input", "val_openmm_v2_raw"):
            continue
        for c in controls:
            if m == c:
                continue
            pids = sorted(set(all_per[m].keys()) & set(all_per[c].keys()))
            raw_ps = []
            block = []
            for mcol, higher_better in metrics:
                vals_m, vals_c = [], []
                for p in pids:
                    vm = all_per[m][p].get(mcol, "")
                    vc = all_per[c][p].get(mcol, "")
                    if vm in ("", "nan", None) or vc in ("", "nan", None):
                        continue
                    fm, fc = float(vm), float(vc)
                    if math.isfinite(fm) and math.isfinite(fc):
                        vals_m.append(fm)
                        vals_c.append(fc)
                if len(vals_m) < 5:
                    continue
                arr_m = np.asarray(vals_m, dtype=np.float64)
                arr_c = np.asarray(vals_c, dtype=np.float64)
                diffs = (arr_m - arr_c) if higher_better else (arr_c - arr_m)
                st = summarize_paired_diffs(diffs, seed=42)
                raw_ps.append(st["p"])
                block.append({
                    "method": m, "control": c, "metric": mcol,
                    "method_mean": round(float(np.mean(vals_m)), 6),
                    "control_mean": round(float(np.mean(vals_c)), 6),
                    **st,
                })
            if block:
                apply_holm(block, p_key="p", out_key="holm")
                paired_rows.extend(block)

    if paired_rows:
        with (OUT_ROOT / "stageC_val69_paired.tsv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(paired_rows)
    print(f"Stage C val_clean(69) evaluation complete: {len(all_summaries)} methods, {len(paired_rows)} paired tests -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
