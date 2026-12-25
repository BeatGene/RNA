#!/usr/bin/env python3
"""Generate objective, data-driven Stage B figures directly from reports/phase7_stageB/."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path("reports/phase7_stageB")
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

METHOD_ORDER = [
    "input",
    "qrnas",
    "briq",
    "rnarefine",
    "openmm_v2_raw",
    "abrefine_1step",
    "abrefine_2step",
    "openmm_v2_1step",
]
METHOD_LABEL = {
    "input": "Raw Input",
    "qrnas": "QRNAS",
    "briq": "RNA-BRiQ",
    "rnarefine": "RNArefine\n(2026)",
    "openmm_v2_raw": "OpenMM v2",
    "abrefine_1step": "ABRefine\n1-step",
    "abrefine_2step": "ABRefine\n2-step",
    "openmm_v2_1step": "1-step +\nOpenMM v2",
}
METHOD_SHORT = {
    "input": "Input",
    "qrnas": "QRNAS",
    "briq": "BRiQ",
    "rnarefine": "RNArefine",
    "openmm_v2_raw": "OpenMM v2",
    "abrefine_1step": "1-step",
    "abrefine_2step": "2-step",
    "openmm_v2_1step": "1-step+OMM v2",
}
METHOD_COLOR = {
    "input": "#94A3B8",
    "qrnas": "#A855F7",
    "briq": "#F97316",
    "rnarefine": "#E11D48",
    "openmm_v2_raw": "#64748B",
    "abrefine_1step": "#60A5FA",
    "abrefine_2step": "#2563EB",
    "openmm_v2_1step": "#0F766E",
}


def load_summary() -> dict[tuple[str, str, str], dict]:
    out = {}
    with (ROOT / "stageB_master_summary.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(r["dataset"], r["subset"], r["method"])] = r
    return out


def load_paired() -> dict[tuple[str, str, str, str, str, str], dict]:
    out = {}
    with (ROOT / "stageB_master_paired.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(r["dataset"], r["subset"], r["scope"], r["method"], r["control"], r["metric"])] = r
    return out


def fig1_four_bench_lddt(S: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.4), dpi=220)
    panels = [
        ("test_frozen_67", "all", "A. test_frozen (n = 67，Protenix rank-1)", (0.650, 0.716)),
        ("casp_rna", "low_homology", "B. CASP15/16-RNA 严格低同源 (n = 15，AF3/Chen 盲测)", (0.600, 0.675)),
        ("foldbench_15", "single_chain_10", "C. FoldBench 单链子集 (n = 10，对单链工具公平对照)", (0.630, 0.702)),
        ("rna_puzzles", "all", "D. RNA-Puzzles 经典从头预测 (n = 15，Das Lab 模型)", (0.535, 0.638)),
    ]
    x = np.arange(len(METHOD_ORDER))
    for ax, (ds, sub, title, ylim) in zip(axes.flat, panels):
        vals = [float(S[(ds, sub, m)]["lddt"]) for m in METHOD_ORDER]
        oks = [int(S[(ds, sub, m)]["n_ok"]) for m in METHOD_ORDER]
        tot = int(S[(ds, sub, "input")]["n_total"])
        cols = [METHOD_COLOR[m] for m in METHOD_ORDER]
        bars = ax.bar(x, vals, width=0.64, color=cols, edgecolor="#0F172A", linewidth=0.7)
        in_v = vals[0]
        ax.axhline(in_v, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.8)
        best_i = int(np.argmax(vals))
        for i, (b, v, ok) in enumerate(zip(bars, vals, oks)):
            txt = f"{v:.4f}"
            if ok < tot and METHOD_ORDER[i] != "input":
                txt += f"\n({ok}/{tot})"
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ylim[1] - ylim[0]) * 0.015,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if i == best_i else "normal",
                color="#0F766E" if i == best_i else "#1E293B",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABEL[m] for m in METHOD_ORDER], fontsize=7.8)
        ax.set_ylim(*ylim)
        ax.set_ylabel("OST 默认 lDDT ↑", fontsize=8.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageB_4bench_lddt.png", dpi=220)
    plt.close(fig)


def fig2_pareto_speed_acc(S: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=220)
    panels = [
        ("test_frozen_67", "all", "A. test_frozen (n = 67，Protenix 输入)"),
        ("casp_rna", "all", "B. CASP15/16-RNA (n = 18，AF3/Chen 盲测输入)"),
    ]
    refiners = ["abrefine_1step", "abrefine_2step", "openmm_v2_1step", "openmm_v2_raw", "qrnas", "rnarefine", "briq"]
    offsets_a = {
        "abrefine_1step": (8, -22),
        "abrefine_2step": (10, 8),
        "openmm_v2_1step": (10, 6),
        "openmm_v2_raw": (10, -14),
        "qrnas": (-78, -8),
        "rnarefine": (-95, 6),
        "briq": (-16, -26),
    }
    offsets_b = {
        "abrefine_1step": (-18, -28),
        "abrefine_2step": (-32, 16),
        "openmm_v2_1step": (10, 8),
        "openmm_v2_raw": (10, -16),
        "qrnas": (-68, 12),
        "rnarefine": (-82, -16),
        "briq": (-74, 12),
    }
    for ax, (ds, sub, title) in zip(axes, panels):
        offsets = offsets_a if ds == "test_frozen_67" else offsets_b
        in_lddt = float(S[(ds, sub, "input")]["lddt"])
        tot = int(S[(ds, sub, "input")]["n_total"])
        ax.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.8, label="Raw Input (ΔlDDT = 0)")
        for m in refiners:
            r = S[(ds, sub, m)]
            t_ok = float(r["mean_sec_ok"])
            d_lddt = float(r["lddt"]) - in_lddt
            ok = int(r["n_ok"])
            size = 75 + 115 * (ok / tot)
            ax.scatter(t_ok, d_lddt, s=size, color=METHOD_COLOR[m], edgecolor="#0F172A", linewidth=1.0, zorder=4)
            dx, dy = offsets[m]
            lbl = f"{METHOD_SHORT[m]}\n({d_lddt:+.4f}, {ok}/{tot})"
            ax.annotate(
                lbl,
                xy=(t_ok, d_lddt),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold" if m in ("openmm_v2_1step", "abrefine_2step") else "normal",
                color="#0F172A",
            )
        ax.set_xscale("log")
        ax.set_xlim(0.1, 2000)
        if ds == "test_frozen_67":
            ax.set_ylim(-0.030, 0.032)
        else:
            ax.set_ylim(-0.045, 0.019)
        ax.set_xlabel("单靶标平均端到端成功耗时（秒，对数坐标）", fontsize=9.2)
        ax.set_ylabel("相对 Raw Input 的平均 ΔlDDT（全集）", fontsize=9.2)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.grid(True, which="major", linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageB_pareto_speed_acc.png", dpi=220)
    plt.close(fig)


def fig3_paired_forest(P: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=220)

    # Panel A: test_frozen (67) & FoldBench (single_chain_10)
    ax = axes[0]
    rows_a = [
        ("test_frozen_67", "all", "all", "openmm_v2_1step", "openmm_v2_raw", "test67: 1s+OMM vs OMM v2 (67)"),
        ("test_frozen_67", "screened64", "all", "openmm_v2_1step", "openmm_v2_raw", "screened64: 1s+OMM vs OMM v2 (64)"),
        ("test_frozen_67", "all", "paired_success", "openmm_v2_1step", "rnarefine", "test67: 1s+OMM vs RNArefine (双成57)"),
        ("test_frozen_67", "all", "paired_success", "openmm_v2_1step", "briq", "test67: 1s+OMM vs BRiQ (双成43)"),
        ("test_frozen_67", "all", "paired_success", "openmm_v2_1step", "qrnas", "test67: 1s+OMM vs QRNAS (双成59)"),
        ("foldbench_15", "single_chain_10", "all", "openmm_v2_1step", "openmm_v2_raw", "FoldBench单链: 1s+OMM vs OMM v2 (10)"),
        ("foldbench_15", "single_chain_10", "paired_success", "openmm_v2_1step", "rnarefine", "FoldBench单链: 1s+OMM vs RNArefine (9)"),
        ("foldbench_15", "single_chain_10", "paired_success", "openmm_v2_1step", "briq", "FoldBench单链: 1s+OMM vs BRiQ (8)"),
    ]
    _draw_forest(ax, P, rows_a, "A. Protenix 预测集（test_frozen 与 FoldBench 单链）", (-0.015, 0.105))

    # Panel B: True cross-predictor OOD (CASP15/16-RNA & RNA-Puzzles)
    ax2 = axes[1]
    rows_b = [
        ("casp_rna", "all", "all", "openmm_v2_1step", "input", "CASP15/16(18): 1s+OMM vs Input"),
        ("casp_rna", "low_homology", "all", "openmm_v2_1step", "openmm_v2_raw", "CASP低同源(15): 1s+OMM vs OMM v2"),
        ("casp_rna", "all", "paired_success", "openmm_v2_1step", "rnarefine", "CASP(双成17): 1s+OMM vs RNArefine"),
        ("casp_rna", "all", "paired_success", "openmm_v2_1step", "briq", "CASP(双成8): 1s+OMM vs BRiQ"),
        ("casp_rna", "low_homology", "all", "openmm_v2_1step", "qrnas", "CASP低同源(15): 1s+OMM vs QRNAS"),
        ("rna_puzzles", "all", "all", "openmm_v2_1step", "openmm_v2_raw", "RNA-Puzzles(15): 1s+OMM vs OMM v2"),
        ("rna_puzzles", "all", "all", "openmm_v2_1step", "rnarefine", "RNA-Puzzles(15): 1s+OMM vs RNArefine"),
        ("rna_puzzles", "all", "paired_success", "openmm_v2_1step", "briq", "RNA-Puzzles(双成11): 1s+OMM vs BRiQ"),
    ]
    _draw_forest(ax2, P, rows_b, "B. 跨预测器公开盲测（CASP15/16 与 RNA-Puzzles）", (-0.025, 0.132))

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageB_paired_forest.png", dpi=220)
    plt.close(fig)


def _draw_forest(ax, P, rows, title, xlim):
    y_pos = np.arange(len(rows))[::-1]
    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.1)
    for yi, (ds, sub, sc, m, c, lbl) in zip(y_pos, rows):
        r = P[(ds, sub, sc, m, c, "lddt")]
        imp = float(r["improvement"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        pv = float(r["p"])
        hp = float(r["holm"])
        if hp < 0.05 and imp > 0:
            col, sig = "#0F766E", f"Holm p={hp:.2g}"
        elif pv < 0.05 and imp > 0:
            col, sig = "#2563EB", f"p={pv:.2g} (Holm NS)"
        elif imp < 0:
            col, sig = "#B91C1C", f"负向 p={pv:.2g}"
        else:
            col, sig = "#64748B", f"NS p={pv:.2g}"
        ax.errorbar(imp, yi, xerr=[[imp - lo], [hi - imp]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6)
        ax.text(hi + (xlim[1] - xlim[0]) * 0.018, yi, f"{imp:+.4f}, {sig}", va="center", ha="left", fontsize=7.4, fontweight="bold" if hp < 0.05 else "normal", color=col)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[5] for x in rows], fontsize=7.9)
    ax.set_xlim(*xlim)
    ax.set_xlabel("配对 ΔlDDT 与 5,000 次 Bootstrap 95% CI（>0 为我方占优）", fontsize=8.8)
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fig4_stereo_and_inf(S: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=220)

    # Panel A: Stereochemistry violation rate (%) across all 4 benchmarks (heatmap-like grouped bars)
    ax = axes[0]
    benches = [
        ("test_frozen_67", "all", "test_frozen (67)"),
        ("foldbench_15", "all", "FoldBench (15)"),
        ("casp_rna", "all", "CASP15/16 (18)"),
        ("rna_puzzles", "all", "RNA-Puzzles (15)"),
    ]
    x = np.arange(len(METHOD_ORDER))
    w = 0.19
    b_cols = ["#0F172A", "#2563EB", "#0F766E", "#F59E0B"]
    for bi, ((ds, sub, blbl), col) in enumerate(zip(benches, b_cols)):
        rates = []
        for m in METHOD_ORDER:
            r = S[(ds, sub, m)]
            rates.append(100.0 * float(r["viol_any_targets"]) / float(r["n_total"]))
        ax.bar(x + (bi - 1.5) * w, rates, w, color=col, alpha=0.88, label=blbl)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABEL[m] for m in METHOD_ORDER], fontsize=7.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("存在任一 OST 立体化学违例的靶标占比 (%)", fontsize=8.8)
    ax.set_title("A. 四基准立体化学违例占比（越低越好，杜绝中位数遮蔽）", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.6, ncol=2, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: INF_all & C3' RMSD trade-off on CASP15/16 (all 18) vs RNA-Puzzles (all 15)
    ax2 = axes[1]
    ds_list = [
        ("test_frozen_67", "all", "test_frozen (67)"),
        ("casp_rna", "all", "CASP15/16 (18)"),
        ("rna_puzzles", "all", "RNA-Puzzles (15)"),
    ]
    show_m = ["input", "openmm_v2_raw", "briq", "rnarefine", "abrefine_2step", "openmm_v2_1step"]
    x2 = np.arange(len(ds_list))
    w2 = 0.13
    for mi, m in enumerate(show_m):
        vals = [float(S[(ds, sub, m)]["inf_all"]) for ds, sub, _ in ds_list]
        bars = ax2.bar(x2 + (mi - 2.5) * w2, vals, w2, color=METHOD_COLOR[m], edgecolor="#0F172A", linewidth=0.5, label=METHOD_SHORT[m])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[2] for d in ds_list], fontsize=8.8)
    ax2.set_ylim(0.62, 0.785)
    ax2.set_ylabel("碱基相互作用保真度 INF_all ↑", fontsize=9.0)
    ax2.set_title("B. 碱基配对/堆叠保真度 INF_all（诚实展示 RNArefine 优势）", fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=7.5, ncol=3, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageB_stereo_and_inf.png", dpi=220)
    plt.close(fig)


def main() -> None:
    S = load_summary()
    P = load_paired()
    fig1_four_bench_lddt(S)
    fig2_pareto_speed_acc(S)
    fig3_paired_forest(P)
    fig4_stereo_and_inf(S)
    print("Generated 4 Stage B figures in", FIGS)


if __name__ == "__main__":
    main()
