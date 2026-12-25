#!/usr/bin/env python3
"""Stage D - N1: Real-Sample Zero-GT QA Accept/Keep Gate (NO Proxy Labels!).

Evaluates zero-ground-truth physical & self-consistency features on REAL refinement outputs
of val_clean (n=69) using strict out-of-fold 5-fold Stratified CV to test whether Accept/Keep
gating genuinely detects degradation (ΔlDDT < 0 or stereochemistry worsening) without hurting
mean OST lDDT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import gemmi
import numpy as np
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from abrefine_rna.evaluation.pt_rescore import apply_holm, summarize_paired_diffs

RO = Path(os.environ.get("ABREFINE_RO_ROOT", "/data/ro"))
VAL_MANIFEST = Path(os.environ.get("ABREFINE_VAL_MANIFEST", str(RO / "data_manifests/val_clean.tsv")))
VAL_PT_DIR = Path(os.environ.get("ABREFINE_VAL_PT_DIR", str(RO / "Data_PT_V2/val")))


def load_cif_coords_aligned(cif_path: Path, pt_data: Dict) -> np.ndarray:
    """Read refined coordinates aligned to the .pt atom order via (label_asym_id, label_seq_id, atom_name)."""
    st = gemmi.read_structure(str(cif_path))
    m0 = st[0]
    lut = {}
    for ch in m0:
        for res in ch:
            seq_s = str(res.seqid.num)
            sub_s = (res.label_seq if res.label_seq is not None else res.seqid.num)
            for at in res:
                if at.element.name.strip().upper() in ("H", "D"):
                    continue
                an = at.name.strip().upper()
                xyz = np.array([at.pos.x, at.pos.y, at.pos.z], dtype=np.float64)
                lut[(ch.name, str(sub_s), an)] = xyz
                lut[(ch.name, seq_s, an)] = xyz
                lut[(str(sub_s), an)] = xyz
                lut[(seq_s, an)] = xyz

    pos_in = pt_data["pos_pred"].float().numpy().astype(np.float64)
    out = pos_in.copy()
    seq_ids = [str(x) for x in pt_data.get("predicted_label_seq_ids", [])]
    ridx = pt_data["residue_index"].long().numpy()
    aid = pt_data["atom_name_id"].long().numpy()
    from abrefine_rna.constants import ID_TO_ATOM_NAME
    ch_id = str(pt_data.get("predicted_chain_id", "A"))
    matched = 0
    for i in range(len(pos_in)):
        ri = int(ridx[i])
        an = ID_TO_ATOM_NAME.get(int(aid[i]), "")
        if ri < len(seq_ids) and an:
            sid = seq_ids[ri]
            xyz = lut.get((ch_id, sid, an))
            if xyz is None:
                xyz = lut.get((sid, an))
            if xyz is not None:
                out[i] = xyz
                matched += 1
    if matched < 0.8 * len(pos_in):
        # Fallback: direct sequential heavy-atom read if same count
        pts = []
        for ch in m0:
            for res in ch:
                for at in res:
                    if at.element.name.strip().upper() not in ("H", "D"):
                        pts.append([at.pos.x, at.pos.y, at.pos.z])
        if len(pts) == len(pos_in):
            out = np.asarray(pts, dtype=np.float64)
    return out


def compute_zero_gt_geom_stats(pos: np.ndarray, pt_data: Dict) -> Dict[str, float]:
    """Pure physical geometry stats requiring ZERO ground truth."""
    bi = pt_data["geometry_bond_index"].long().numpy()
    ideal = pt_data["ideal_bond_length"].float().numpy()
    if bi.shape[1] > 0:
        d = np.linalg.norm(pos[bi[0]] - pos[bi[1]], axis=-1)
        dev = np.abs(d - ideal)
        bond_viol_rate = float(np.mean(dev > 0.05))
        bond_dev_mean = float(np.mean(dev))
        bond_dev_max = float(np.max(dev))
    else:
        bond_viol_rate = bond_dev_mean = bond_dev_max = 0.0

    # Non-bonded clash check (< 2.15 A excluding 1-2/1-3/1-4 pairs)
    excl = pt_data["clash_exclusion_index"].long().numpy()
    excl_set = set()
    for a, b in zip(excl[0], excl[1]):
        excl_set.add((int(a), int(b)))
        excl_set.add((int(b), int(a)))
    t_pos = torch.from_numpy(pos).float()
    dmat = torch.cdist(t_pos, t_pos)
    n = len(pos)
    mask = torch.triu(torch.ones((n, n), dtype=torch.bool), diagonal=1)
    ii, jj = ((dmat < 2.15) & mask).nonzero(as_tuple=True)
    clashes = 0
    severe_clashes = 0
    for a, b in zip(ii.tolist(), jj.tolist()):
        if (a, b) not in excl_set:
            clashes += 1
            if float(dmat[a, b].item()) < 1.80:
                severe_clashes += 1

    return {
        "bond_viol_rate": bond_viol_rate,
        "bond_dev_mean": bond_dev_mean,
        "bond_dev_max": bond_dev_max,
        "clash_count": float(clashes),
        "clash_per_res": float(clashes) / max(1.0, float(pt_data["residue_type_id"].numel())),
        "severe_clashes": float(severe_clashes),
    }


def load_scores(tsv_path: Path) -> Dict[str, Dict]:
    out = {}
    with tsv_path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            pid = (r.get("pdb_id") or r.get("pid") or "").upper()
            out[pid] = r
    return out


def eval_gate_oof(
    X: np.ndarray,
    y_deg: np.ndarray,
    lddt_in: np.ndarray,
    lddt_ref: np.ndarray,
    viol_in: np.ndarray,
    viol_ref: np.ndarray,
    model_name: str,
    clf_builder,
    thresholds: List[float],
) -> Dict:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = np.zeros(len(y_deg), dtype=np.float64)
    for tr, va in skf.split(X, y_deg):
        clf = clf_builder()
        clf.fit(X[tr], y_deg[tr])
        oof_prob[va] = clf.predict_proba(X[va])[:, 1]

    auroc = float(roc_auc_score(y_deg, oof_prob)) if len(np.unique(y_deg)) > 1 else float("nan")
    ap = float(average_precision_score(y_deg, oof_prob)) if len(np.unique(y_deg)) > 1 else float("nan")

    sweep = []
    for thr in thresholds:
        reject = oof_prob >= thr
        lddt_gated = np.where(reject, lddt_in, lddt_ref)
        viol_gated = np.where(reject, viol_in, viol_ref)
        st_vs_ref = summarize_paired_diffs(lddt_gated - lddt_ref, seed=42)
        st_vs_in = summarize_paired_diffs(lddt_gated - lddt_in, seed=42)
        deg_before = int(np.sum((lddt_ref - lddt_in) < 0))
        deg_after = int(np.sum((lddt_gated - lddt_in) < 0))
        tp = int(np.sum(reject & (y_deg == 1)))
        fp = int(np.sum(reject & (y_deg == 0)))
        fn = int(np.sum((~reject) & (y_deg == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        sweep.append({
            "threshold": thr,
            "n_rejected": int(reject.sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "deg_before": deg_before,
            "deg_after": deg_after,
            "lddt_ref": round(float(np.mean(lddt_ref)), 6),
            "lddt_gated": round(float(np.mean(lddt_gated)), 6),
            "net_delta_vs_ref": round(float(np.mean(lddt_gated - lddt_ref)), 6),
            "p_vs_ref": st_vs_ref["p"],
            "delta_vs_input": round(float(np.mean(lddt_gated - lddt_in)), 6),
            "p_vs_input": st_vs_in["p"],
            "viol_any_ref": int(np.sum(viol_ref > 0)),
            "viol_any_gated": int(np.sum(viol_gated > 0)),
        })
    return {
        "model": model_name,
        "n_samples": int(len(y_deg)),
        "n_pos_degraded": int(y_deg.sum()),
        "oof_auroc": round(auroc, 4),
        "oof_ap": round(ap, 4),
        "oof_probs": [round(float(x), 4) for x in oof_prob],
        "threshold_sweep": sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage D N1 Real-Sample QA Accept/Keep Gate.")
    parser.add_argument("--ref-cif-dir", type=Path, required=True)
    parser.add_argument("--ref-scores-tsv", type=Path, required=True)
    parser.add_argument("--in-scores-tsv", type=Path, required=True)
    parser.add_argument("--step2-cif-dir", type=Path, default=None, help="Optional 2-step CIF dir for step consistency")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", type=str, default="locked_model")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sc_in = load_scores(args.in_scores_tsv)
    sc_ref = load_scores(args.ref_scores_tsv)

    rows = []
    with VAL_MANIFEST.open(encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f, delimiter="\t"))

    for r in manifest_rows:
        pid = r["pdb_id"].upper()
        seed = int(r["protenix_seed"])
        samp = int(r["protenix_sample"])
        pt_p = VAL_PT_DIR / pid.lower() / f"seed_{seed}" / f"sample_{samp}.pt"
        if not pt_p.is_file():
            pt_p = VAL_PT_DIR / pid / f"seed_{seed}" / f"sample_{samp}.pt"
        d = torch.load(pt_p, map_location="cpu", weights_only=False)
        pos_in = d["pos_pred"].float().numpy().astype(np.float64)
        pos_ref = load_cif_coords_aligned(args.ref_cif_dir / f"{pid}.cif", d)

        disp = np.linalg.norm(pos_ref - pos_in, axis=-1)
        g_in = compute_zero_gt_geom_stats(pos_in, d)
        g_ref = compute_zero_gt_geom_stats(pos_ref, d)

        plddt = d["atom_plddt"].float().numpy() if "atom_plddt" in d else np.full(len(pos_in), 0.7)
        n_res = int(d["residue_type_id"].numel())

        step12_cos = 0.0
        step12_ratio = 0.0
        if args.step2_cif_dir is not None and (args.step2_cif_dir / f"{pid}.cif").is_file():
            pos_s2 = load_cif_coords_aligned(args.step2_cif_dir / f"{pid}.cif", d)
            v1 = pos_ref - pos_in
            v2 = pos_s2 - pos_ref
            n1 = np.linalg.norm(v1, axis=-1)
            n2 = np.linalg.norm(v2, axis=-1)
            cos = np.sum(v1 * v2, axis=-1) / (np.maximum(n1, 1e-6) * np.maximum(n2, 1e-6))
            step12_cos = float(np.mean(cos))
            step12_ratio = float(np.mean(n2) / max(1e-6, float(np.mean(n1))))

        li = float(sc_in[pid]["lddt"])
        lr = float(sc_ref[pid]["lddt"])
        vi = int(
            float(sc_in[pid].get("model_clashes", sc_in[pid].get("clashes", 0)))
            + float(sc_in[pid].get("model_bad_bonds", sc_in[pid].get("bad_bonds", 0)))
            + float(sc_in[pid].get("model_bad_angles", sc_in[pid].get("bad_angles", 0)))
        )
        vr = int(
            float(sc_ref[pid].get("model_clashes", sc_ref[pid].get("clashes", 0)))
            + float(sc_ref[pid].get("model_bad_bonds", sc_ref[pid].get("bad_bonds", 0)))
            + float(sc_ref[pid].get("model_bad_angles", sc_ref[pid].get("bad_angles", 0)))
        )

        rows.append({
            "pdb_id": pid,
            "n_res": n_res,
            "log_n_res": math.log(max(1, n_res)),
            "plddt_mean": float(np.mean(plddt)),
            "plddt_p10": float(np.percentile(plddt, 10)),
            "disp_mean": float(np.mean(disp)),
            "disp_p95": float(np.percentile(disp, 95)),
            "disp_max": float(np.max(disp)),
            "in_bond_viol_rate": g_in["bond_viol_rate"],
            "out_bond_viol_rate": g_ref["bond_viol_rate"],
            "delta_bond_viol": g_ref["bond_viol_rate"] - g_in["bond_viol_rate"],
            "out_bond_dev_max": g_ref["bond_dev_max"],
            "in_clash_per_res": g_in["clash_per_res"],
            "out_clash_per_res": g_ref["clash_per_res"],
            "delta_clash_count": g_ref["clash_count"] - g_in["clash_count"],
            "step12_cos": step12_cos,
            "step12_ratio": step12_ratio,
            "lddt_in": li,
            "lddt_ref": lr,
            "delta_lddt": lr - li,
            "viol_in": vi,
            "viol_ref": vr,
            "delta_viol": vr - vi,
        })

    feat_cols = [
        "log_n_res", "plddt_mean", "plddt_p10", "disp_mean", "disp_p95", "disp_max",
        "in_bond_viol_rate", "out_bond_viol_rate", "delta_bond_viol", "out_bond_dev_max",
        "in_clash_per_res", "out_clash_per_res", "delta_clash_count", "step12_cos", "step12_ratio",
    ]
    X = np.array([[r[c] for c in feat_cols] for r in rows], dtype=np.float64)
    lddt_in = np.array([r["lddt_in"] for r in rows], dtype=np.float64)
    lddt_ref = np.array([r["lddt_ref"] for r in rows], dtype=np.float64)
    viol_in = np.array([r["viol_in"] for r in rows], dtype=np.float64)
    viol_ref = np.array([r["viol_ref"] for r in rows], dtype=np.float64)

    # Label 1: True degradation (ΔlDDT < 0)
    y_neg = (lddt_ref - lddt_in < 0.0).astype(int)
    # Label 2: Noticeable degradation (ΔlDDT < -0.005) or viol worse
    y_drop = (lddt_ref - lddt_in < -0.005).astype(int)

    # Pure physics rule-based gates (zero learned weights, zero leakage!)
    phys_rules = {}
    rule_defs = {
        "rule_clash_increase": np.array([r["delta_clash_count"] > 0 for r in rows]),
        "rule_bond_increase_gt2pct": np.array([r["delta_bond_viol"] > 0.02 for r in rows]),
        "rule_clash_or_bond_gt2pct": np.array([(r["delta_clash_count"] > 0) or (r["delta_bond_viol"] > 0.02) for r in rows]),
        "rule_disp_p95_gt0.45A": np.array([r["disp_p95"] > 0.45 for r in rows]),
    }
    for rname, rej in rule_defs.items():
        lg = np.where(rej, lddt_in, lddt_ref)
        vg = np.where(rej, viol_in, viol_ref)
        st = summarize_paired_diffs(lg - lddt_ref, seed=42)
        tp = int(np.sum(rej & (y_neg == 1)))
        fp = int(np.sum(rej & (y_neg == 0)))
        phys_rules[rname] = {
            "n_rejected": int(rej.sum()),
            "tp_deg": tp,
            "fp_gain_lost": fp,
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, int(y_neg.sum())), 4),
            "lddt_ref": round(float(np.mean(lddt_ref)), 6),
            "lddt_gated": round(float(np.mean(lg)), 6),
            "net_delta_vs_ref": round(float(np.mean(lg - lddt_ref)), 6),
            "p_vs_ref": st["p"],
            "viol_any_ref": int(np.sum(viol_ref > 0)),
            "viol_any_gated": int(np.sum(vg > 0)),
        }

    cv_results = {}
    if int(y_neg.sum()) >= 5 and int((1 - y_neg).sum()) >= 5:
        cv_results["logreg_y_neg"] = eval_gate_oof(
            X, y_neg, lddt_in, lddt_ref, viol_in, viol_ref,
            "LogReg_L2 (ΔlDDT<0)",
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000, random_state=42)),
            [0.35, 0.45, 0.50, 0.55, 0.65, 0.75],
        )
        cv_results["gbt_y_neg"] = eval_gate_oof(
            X, y_neg, lddt_in, lddt_ref, viol_in, viol_ref,
            "ShallowGBT (ΔlDDT<0)",
            lambda: GradientBoostingClassifier(n_estimators=40, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42),
            [0.25, 0.35, 0.45, 0.55, 0.65],
        )

    # Save per-target feature table & report
    with (args.out_dir / f"{args.tag}_n1_features.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    report = {
        "tag": args.tag,
        "n_targets": len(rows),
        "n_degraded_lt0": int(y_neg.sum()),
        "n_degraded_lt_neg005": int(y_drop.sum()),
        "mean_lddt_in": round(float(np.mean(lddt_in)), 6),
        "mean_lddt_ref": round(float(np.mean(lddt_ref)), 6),
        "mean_delta_lddt": round(float(np.mean(lddt_ref - lddt_in)), 6),
        "feature_names": feat_cols,
        "physics_rules": phys_rules,
        "cv_models": cv_results,
    }
    (args.out_dir / f"{args.tag}_n1_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "tag": args.tag,
        "n_deg": int(y_neg.sum()),
        "physics_rules": phys_rules,
        "cv_auroc": {k: v["oof_auroc"] for k, v in cv_results.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
