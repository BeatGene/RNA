#!/usr/bin/env python3
"""Generate objective, data-driven Stage D figures directly from reports/phase7_stageD/."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path("reports/phase7_stageD")
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def fig1_n1_qa_gate() -> None:
    d_pure = json.loads((ROOT / "n1_qa/n5n6_trb_ep10_2step_n1_report.json").read_text(encoding="utf-8"))
    d_hyb = json.loads((ROOT / "n1_qa/n5n6_trb_ep10_2step_omm_n1_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)

    # Panel A: Threshold sweep (n_rejected vs net ΔlDDT vs Ref)
    ax = axes[0]
    ax.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.1, label="无门控基线 (ΔlDDT = 0)")

    sw_p = d_pure["cv_models"]["logreg_y_neg"]["threshold_sweep"]
    ax.plot([x["n_rejected"] for x in sw_p], [x["net_delta_vs_ref"] for x in sw_p], "o-", color="#2563EB", lw=1.8, markersize=5.5,
            label=f"纯神经 LogReg (5折 AUROC={d_pure['cv_models']['logreg_y_neg']['oof_auroc']:.3f})")

    sw_h = d_hyb["cv_models"]["logreg_y_neg"]["threshold_sweep"]
    ax.plot([x["n_rejected"] for x in sw_h], [x["net_delta_vs_ref"] for x in sw_h], "s--", color="#64748B", lw=1.5, markersize=5.0,
            label=f"混合 LogReg (5折 AUROC={d_hyb['cv_models']['logreg_y_neg']['oof_auroc']:.3f})")

    sw_g = d_hyb["cv_models"]["gbt_y_neg"]["threshold_sweep"]
    ax.plot([x["n_rejected"] for x in sw_g], [x["net_delta_vs_ref"] for x in sw_g], "^-", color="#7C3AED", lw=1.8, markersize=6.0,
            label=f"混合 Shallow GBT (5折 AUROC={d_hyb['cv_models']['gbt_y_neg']['oof_auroc']:.3f})")

    # Zero-parameter physical clash rule on pure neural
    r_cl = d_pure["physics_rules"]["rule_clash_increase"]
    ax.scatter([r_cl["n_rejected"]], [r_cl["net_delta_vs_ref"]], s=140, marker="*", color="#0F766E", edgecolor="#0F172A", zorder=6,
               label="零参数物理规则：碰撞净增回退 (纯神经)")
    ax.annotate(f"零参数碰撞回退\n拒{r_cl['n_rejected']}中{r_cl['tp_deg']} (P=75%)\nΔ={r_cl['net_delta_vs_ref']:+.4f} (p=0.38 NS)",
                xy=(r_cl["n_rejected"], r_cl["net_delta_vs_ref"]), xytext=(7.5, 0.0014),
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2), fontsize=7.8, fontweight="bold", color="#0F766E")

    ax.set_xlim(-1, 36)
    ax.set_ylim(-0.0115, 0.0038)
    ax.set_xlabel("Accept/Keep 门控拒绝（回退输入）的靶标数（分母 = 69）", fontsize=9.0)
    ax.set_ylabel("开启门控后的真实净 ΔlDDT（相对不门控）", fontsize=9.0)
    ax.set_title("A. 真实样本 N1 门控阈值扫描（严禁代理标签，5 折 OOF）", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.4, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Bar comparison of physics rules & CV AUROC
    ax2 = axes[1]
    cats = ["纯神经\n无门控", "纯神经 +\n碰撞回退(0参)", "纯神经 +\nLogReg(thr=0.75)", "混合\n无门控", "混合 +\nGBT(thr=0.55)"]
    lddts = [
        d_pure["mean_lddt_ref"],
        d_pure["physics_rules"]["rule_clash_increase"]["lddt_gated"],
        d_pure["cv_models"]["logreg_y_neg"]["threshold_sweep"][-1]["lddt_gated"],
        d_hyb["mean_lddt_ref"],
        d_hyb["cv_models"]["gbt_y_neg"]["threshold_sweep"][-1]["lddt_gated"],
    ]
    viols = [
        d_pure["physics_rules"]["rule_clash_increase"]["viol_any_ref"],
        d_pure["physics_rules"]["rule_clash_increase"]["viol_any_gated"],
        d_pure["cv_models"]["logreg_y_neg"]["threshold_sweep"][-1]["viol_any_gated"],
        d_hyb["physics_rules"]["rule_clash_increase"]["viol_any_ref"],
        d_hyb["cv_models"]["gbt_y_neg"]["threshold_sweep"][-1]["viol_any_gated"],
    ]
    cols = ["#60A5FA", "#0F766E", "#2563EB", "#475569", "#7C3AED"]
    x = np.arange(len(cats))
    bars = ax2.bar(x, lddts, width=0.56, color=cols, edgecolor="#0F172A", linewidth=0.7)
    for b, v, vl in zip(bars, lddts, viols):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0002, f"{v:.4f}\n(违例 {vl}/69)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylim(0.635, 0.6435)
    ax2.set_ylabel("val_clean (n = 69) OST 默认 lDDT ↑", fontsize=9.0)
    ax2.set_title("B. 门控前后均值与违例变化（所有门控净增均 p≥0.37 NS）", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageD_n1_qa_gate.png", dpi=220)
    plt.close(fig)


def fig2_n7_decomposition() -> None:
    js = json.loads((ROOT / "n7_rerank/n7_summary.json").read_text(encoding="utf-8"))
    S = js["summaries"]

    order = [
        ("rank1_raw", "① Protenix\nrank-1 原始"),
        ("rank1_ref", "② rank-1 +\nv2 纯神经"),
        ("topk_raw_consensus", "③a Top-10\n纯共识重排"),
        ("topk_ref_rerank", "③b Top-10\n批量精修+重排"),
        ("topk_ref_rerank_omm", "③c Top-10 精修\n+重排+OMM v2"),
        ("topk_ref_oracle", "理论上限\nTop-10 Oracle"),
    ]
    cols = ["#94A3B8", "#2563EB", "#F59E0B", "#0EA5E9", "#0F766E", "#64748B"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5), dpi=220)
    x = np.arange(len(order))

    # Panel A: lDDT & violations
    ax = axes[0]
    lddts = [S[k]["lddt_mean"] for k, _ in order]
    viols = [S[k]["viol_any_targets"] for k, _ in order]
    bars = ax.bar(x, lddts, width=0.58, color=cols, edgecolor="#0F172A", linewidth=0.7)
    for i, (b, v, vl) in enumerate(zip(bars, lddts, viols)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}\n(违例{vl})", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold" if i in (3, 4) else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([o[1] for o in order], fontsize=7.9)
    ax.set_ylim(0.600, 0.664)
    ax.set_ylabel("val_clean (n = 69) OST 默认 lDDT ↑", fontsize=9.0)
    ax.set_title("A. 三段式独立贡献拆解：OST 默认 lDDT 与违例靶标数", fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Global topology (C3' RMSD & TM-score)
    ax2 = axes[1]
    c3s = [S[k]["c3_rmsd_mean"] for k, _ in order]
    tms = [S[k]["tm_score_mean"] for k, _ in order]
    b2 = ax2.bar(x, c3s, width=0.55, color=cols, alpha=0.85, edgecolor="#0F172A", linewidth=0.7, label="C3′ RMSD (Å ↓, 左轴)")
    for b, v in zip(b2, c3s):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}Å", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([o[1] for o in order], fontsize=7.9)
    ax2.set_ylim(7.5, 12.2)
    ax2.set_ylabel("C3′ RMSD (Å ↓，越低越好)", fontsize=9.0)

    ax2r = ax2.twinx()
    ax2r.plot(x, tms, "D-", color="#E11D48", linewidth=2.0, markersize=6.5, label="TM-score (↑, 右轴)")
    for xi, tv in zip(x, tms):
        dy = -0.0032 if xi == 2 else 0.0018
        ax2r.text(xi, tv + dy, f"{tv:.4f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=7.3, color="#BE123C", fontweight="bold")
    ax2r.set_ylim(0.355, 0.408)
    ax2r.set_ylabel("TM-score (↑，越高越好)", fontsize=9.0, color="#BE123C")
    ax2.set_title("B. 全局拓扑跃迁：C3′ RMSD 降幅 (-1.13 Å) 与 TM-score", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageD_n7_decomposition.png", dpi=220)
    plt.close(fig)


def fig3_n7_paired_forest() -> None:
    P = {}
    with (ROOT / "n7_rerank/n7_paired_decomposition.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            P[(r["method"], r["control"], r["metric"])] = r

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=220)
    specs = [
        ("rank1_ref", "rank1_raw", "② rank-1 精修 vs ① 原始"),
        ("topk_raw_consensus", "rank1_raw", "③a 纯共识重排 vs ① 原始"),
        ("topk_ref_rerank", "topk_raw_consensus", "③b 批量精修+重排 vs ③a 纯共识"),
        ("topk_ref_rerank", "rank1_raw", "③b 批量精修+重排 vs ① 原始"),
        ("topk_ref_rerank_omm", "rank1_raw", "③c 精修+重排+OMM vs ① 原始"),
        ("topk_ref_rerank_omm", "rank1_ref_omm", "③c 精修+重排+OMM vs ② 混合精修"),
    ]
    _plot_f(axes[0], P, specs, "lddt", "A. N7 分解配对 ΔlDDT（val_clean, n = 69）", (-0.006, 0.072))
    _plot_f(axes[1], P, specs, "c3_rmsd", "B. N7 分解配对 ΔC3′ RMSD（Å，>0 为降低）", (-0.30, 2.85))
    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageD_n7_paired_forest.png", dpi=220)
    plt.close(fig)


def _plot_f(ax, P, specs, metric, title, xlim):
    y = np.arange(len(specs))[::-1]
    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.1)
    for yi, (m, c, lbl) in zip(y, specs):
        r = P[(m, c, metric)]
        imp, lo, hi, pv, hp = float(r["improvement"]), float(r["ci_low"]), float(r["ci_high"]), float(r["p"]), float(r["holm"])
        if hp < 0.05 and imp > 0:
            col, sig = "#0F766E", f"Holm p={hp:.2g}"
        elif pv < 0.05 and imp > 0:
            col, sig = "#2563EB", f"p={pv:.2g} (Holm NS)"
        else:
            col, sig = "#64748B", f"NS p={pv:.2g}"
        ax.errorbar(imp, yi, xerr=[[imp - lo], [hi - imp]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6.2)
        fmt_v = f"{imp:+.4f}" if metric == "lddt" else f"{imp:+.3f}Å"
        ax.text(hi + (xlim[1] - xlim[0]) * 0.018, yi, f"{fmt_v}, {sig}", va="center", ha="left", fontsize=7.5, fontweight="bold" if hp < 0.05 else "normal", color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([x[2] for x in specs], fontsize=8.0)
    ax.set_xlim(*xlim)
    ax.set_xlabel("配对均值改善及 5,000 次 Bootstrap 95% CI", fontsize=8.8)
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    fig1_n1_qa_gate()
    fig2_n7_decomposition()
    fig3_n7_paired_forest()
    print("Generated 3 Stage D figures in", FIGS)


if __name__ == "__main__":
    main()
