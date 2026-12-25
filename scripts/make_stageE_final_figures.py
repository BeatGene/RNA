#!/usr/bin/env python3
"""Generate publication-grade Phase 7 Final figures directly from reports/phase7_stageE/ & stageC/D."""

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

ROOT = Path("reports/phase7_stageE")
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

METHODS = [
    "input", "qrnas", "briq", "rnarefine", "openmm_v2_raw",
    "abrefine_2step", "openmm_v2_1step", "abrefine_v2_2step", "abrefine_v2_2step_omm",
]
MLBL = {
    "input": "Input",
    "qrnas": "QRNAS",
    "briq": "BRiQ",
    "rnarefine": "RNArefine\n(2026)",
    "openmm_v2_raw": "OpenMM\nv2",
    "abrefine_2step": "v1\n2-step",
    "openmm_v2_1step": "v1+OMM\nv2",
    "abrefine_v2_2step": "v2\n2-step",
    "abrefine_v2_2step_omm": "v2+OMM\nv2",
}
MCOL = {
    "input": "#94A3B8",
    "qrnas": "#A855F7",
    "briq": "#F97316",
    "rnarefine": "#E11D48",
    "openmm_v2_raw": "#64748B",
    "abrefine_2step": "#93C5FD",
    "openmm_v2_1step": "#3B82F6",
    "abrefine_v2_2step": "#0EA5E9",
    "abrefine_v2_2step_omm": "#0F766E",
}


def load_summary() -> dict[tuple[str, str, str], dict]:
    out = {}
    with (ROOT / "stageE_master_summary.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(r["dataset"], r["subset"], r["method"])] = r
    return out


def load_paired() -> dict[tuple[str, str, str, str, str, str], dict]:
    out = {}
    with (ROOT / "stageE_master_paired.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(r["dataset"], r["subset"], r["scope"], r["method"], r["control"], r["metric"])] = r
    return out


def fig1_4bench_master_lddt(S: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 6.4), dpi=220)
    panels = [
        ("test_frozen_67", "screened64", "A. test_frozen 去重 screened64 (n = 64，Protenix)", (0.645, 0.710)),
        ("casp_rna", "low_homology", "B. CASP15/16-RNA 严格低同源 (n = 15，AF3/Chen 盲测)", (0.602, 0.672)),
        ("foldbench_15", "single_chain_10", "C. FoldBench 单链子集 (n = 10，公平单链对照)", (0.632, 0.699)),
        ("rna_puzzles", "all", "D. RNA-Puzzles 经典从头预测 (n = 15，Das Lab)", (0.538, 0.635)),
    ]
    x = np.arange(len(METHODS))
    for ax, (ds, sub, title, ylim) in zip(axes.flat, panels):
        vals = [float(S[(ds, sub, m)]["lddt"]) for m in METHODS]
        bars = ax.bar(x, vals, width=0.66, color=[MCOL[m] for m in METHODS], edgecolor="#0F172A", linewidth=0.65)
        ax.axhline(vals[0], color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.8)
        best_i = int(np.argmax(vals))
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.015, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold" if i in (best_i, 7, 8) else "normal",
                    color="#0F766E" if i == best_i else "#1E293B")
        ax.set_xticks(x)
        ax.set_xticklabels([MLBL[m] for m in METHODS], fontsize=7.4)
        ax.set_ylim(*ylim)
        ax.set_ylabel("OST 默认 lDDT ↑", fontsize=8.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(FIGS / "fig_phase7_final_4bench_lddt.png", dpi=220)
    plt.close(fig)


def fig2_v1_vs_v2_aa_and_inf(S: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)
    benches = [
        ("test_frozen_67", "all", "test_frozen\n(67)"),
        ("foldbench_15", "single_chain_10", "FoldBench\n单链(10)"),
        ("casp_rna", "low_homology", "CASP15/16\n低同源(15)"),
        ("rna_puzzles", "all", "RNA-Puzzles\n(15)"),
    ]
    show = ["openmm_v2_raw", "rnarefine", "abrefine_2step", "openmm_v2_1step", "abrefine_v2_2step", "abrefine_v2_2step_omm"]
    x = np.arange(len(benches))
    w = 0.13

    # Panel A: ΔAA RMSD vs Input (>0 = lower/better RMSD)
    ax = axes[0]
    ax.axhline(0.0, color="#DC2626", linestyle="--", linewidth=1.0)
    for mi, m in enumerate(show):
        diffs = [float(S[(ds, sub, "input")]["all_atom_rmsd"]) - float(S[(ds, sub, m)]["all_atom_rmsd"]) for ds, sub, _ in benches]
        ax.bar(x + (mi - 2.5) * w, diffs, w, color=MCOL[m], edgecolor="#0F172A", linewidth=0.5, label=MLBL[m].replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([b[2] for b in benches], fontsize=8.4)
    ax.set_ylim(-0.12, 0.068)
    ax.set_ylabel("相对 Input 的 Δ全原子 RMSD (Å，>0 为改善)", fontsize=8.8)
    ax.set_title("A. v2 在全部 4 大基准一致取得最优全原子 RMSD 降幅", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.3, ncol=2, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Test67 3-seed stability + N7 blind test jump
    ax2 = axes[1]
    n7 = json.loads((ROOT / "n7_test67/n7_summary.json").read_text(encoding="utf-8"))["summaries"]
    s3 = json.loads((ROOT / "stageE_3seed_test67.json").read_text(encoding="utf-8"))["all67"]

    cats = [
        "Input\nrank-1", "Top-10\n纯共识", "OpenMM\nv2", "N4 CCD\n3-seed",
        "v1 混合\n(EP06)", "v2 纯神经\n2-step", "v2 混合\n+OMM", "v2+N7\n批量重排", "Top-10\nOracle",
    ]
    vals = [
        n7["rank1_raw"]["lddt_mean"],
        n7["topk_raw_consensus"]["lddt_mean"],
        float(S[("test_frozen_67", "all", "openmm_v2_raw")]["lddt"]),
        s3["2step_omm"]["mean_std"]["lddt"]["mean"],
        float(S[("test_frozen_67", "all", "openmm_v2_1step")]["lddt"]),
        float(S[("test_frozen_67", "all", "abrefine_v2_2step")]["lddt"]),
        float(S[("test_frozen_67", "all", "abrefine_v2_2step_omm")]["lddt"]),
        n7["topk_ref_rerank"]["lddt_mean"],
        n7["topk_ref_oracle"]["lddt_mean"],
    ]
    errs = [0, 0, 0, s3["2step_omm"]["mean_std"]["lddt"]["std"], 0, 0, 0, 0, 0]
    cols = ["#94A3B8", "#F59E0B", "#64748B", "#60A5FA", "#3B82F6", "#0EA5E9", "#0F766E", "#047857", "#475569"]
    x2 = np.arange(len(cats))
    b2 = ax2.bar(x2, vals, width=0.62, yerr=errs, capsize=3, color=cols, edgecolor="#0F172A", linewidth=0.65)
    for i, (b, v) in enumerate(zip(b2, vals)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold" if i in (5, 6, 7) else "normal", rotation=90)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylim(0.672, 0.720)
    ax2.set_ylabel("test_frozen (n = 67) OST 默认 lDDT ↑", fontsize=8.8)
    ax2.set_title("B. test_frozen (67) 全阶梯盲测：单模型 v2 到 N7 双引擎跃升", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_phase7_final_v2_and_n7.png", dpi=220)
    plt.close(fig)


def fig3_final_paired_forest(P: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5), dpi=220)
    rows_a = [
        ("test_frozen_67", "all", "all", "abrefine_v2_2step_omm", "input", "test67: v2+OMM vs Input"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step_omm", "openmm_v2_raw", "test67: v2+OMM vs OpenMM v2"),
        ("test_frozen_67", "screened64", "all", "abrefine_v2_2step_omm", "openmm_v2_raw", "screened64: v2+OMM vs OpenMM v2"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step_omm", "rnarefine", "test67: v2+OMM vs RNArefine"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step_omm", "briq", "test67: v2+OMM vs RNA-BRiQ"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step", "openmm_v2_raw", "test67: v2纯神经 vs OpenMM v2"),
        ("casp_rna", "low_homology", "all", "abrefine_v2_2step_omm", "input", "CASP低同源(15): v2+OMM vs Input"),
        ("casp_rna", "low_homology", "all", "abrefine_v2_2step_omm", "briq", "CASP低同源(15): v2+OMM vs BRiQ"),
    ]
    _plot_f(axes[0], P, rows_a, "lddt", "A. ABRefine-RNA v2 跨基准精确配对 ΔlDDT", (-0.005, 0.088))

    rows_b = [
        ("test_frozen_67", "all", "all", "abrefine_v2_2step", "input", "test67: v2纯神经 vs Input"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step", "openmm_v2_raw", "test67: v2纯神经 vs OpenMM v2"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step_omm", "openmm_v2_1step", "test67: v2+OMM vs v1+OMM"),
        ("test_frozen_67", "screened64", "all", "abrefine_v2_2step_omm", "openmm_v2_1step", "screened64: v2+OMM vs v1+OMM"),
        ("test_frozen_67", "all", "all", "abrefine_v2_2step_omm", "rnarefine", "test67: v2+OMM vs RNArefine"),
        ("casp_rna", "low_homology", "all", "abrefine_v2_2step", "input", "CASP低同源(15): v2纯神经 vs Input"),
        ("casp_rna", "low_homology", "all", "abrefine_v2_2step", "openmm_v2_raw", "CASP低同源(15): v2纯神经 vs OMM v2"),
        ("rna_puzzles", "all", "all", "abrefine_v2_2step", "openmm_v2_raw", "RNA-Puzzles(15): v2纯神经 vs OMM v2"),
    ]
    _plot_f(axes[1], P, rows_b, "all_atom_rmsd", "B. ABRefine-RNA v2 跨基准精确配对 Δ全原子 RMSD (Å)", (-0.005, 0.125))
    plt.tight_layout()
    fig.savefig(FIGS / "fig_phase7_final_paired_forest.png", dpi=220)
    plt.close(fig)


def _plot_f(ax, P, rows, metric, title, xlim):
    y = np.arange(len(rows))[::-1]
    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.1)
    for yi, (ds, sub, sc, m, c, lbl) in zip(y, rows):
        r = P[(ds, sub, sc, m, c, metric)]
        imp, lo, hi, pv, hp = float(r["improvement"]), float(r["ci_low"]), float(r["ci_high"]), float(r["p"]), float(r["holm"])
        if hp < 0.05 and imp > 0:
            col, sig = "#0F766E", f"Holm p={hp:.2g}"
        elif pv < 0.05 and imp > 0:
            col, sig = "#2563EB", f"p={pv:.2g} (Holm NS)"
        else:
            col, sig = "#64748B", f"NS p={pv:.2g}"
        ax.errorbar(imp, yi, xerr=[[imp - lo], [hi - imp]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6)
        unit = "" if metric == "lddt" else "Å"
        ax.text(hi + (xlim[1] - xlim[0]) * 0.018, yi, f"{imp:+.4f}{unit}, {sig}", va="center", ha="left", fontsize=7.3,
                fontweight="bold" if hp < 0.05 else "normal", color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([x[5] for x in rows], fontsize=7.8)
    ax.set_xlim(*xlim)
    ax.set_xlabel("配对均值改善与 5,000 次 Bootstrap 95% CI（>0 为我方占优）", fontsize=8.6)
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    S = load_summary()
    P = load_paired()
    fig1_4bench_master_lddt(S)
    fig2_v1_vs_v2_aa_and_inf(S)
    fig3_final_paired_forest(P)
    print("Generated 3 Phase 7 Final figures in", FIGS)


if __name__ == "__main__":
    main()
