#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Phase 5 final evaluation & thesis deliverables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

OUT_DIR = Path("reports/phase5/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#1F7A8C"
CORAL = "#D62828"
AMBER = "#D97706"
GREEN = "#1E7E62"
PURPLE = "#6B4C9A"
SLATE = "#5C6773"
GRAY = "#9AA5B1"
BG = "#F8FAFC"


def load_summary_map(path: str) -> dict:
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    out = {}
    for r in rows:
        if r["group"] == "all":
            out.setdefault(r["model"], {})[r["metric"]] = r
    return out


def load_strat_map(path: str) -> dict:
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    out = {}
    for r in rows:
        out.setdefault(r["model"], {}).setdefault(r["group"], {})[r["metric"]] = r
    return out


def fig1_test_frozen_main() -> None:
    """Fig 1: Locked test_frozen (n=67) main benchmark & head-to-head vs Raw+OpenMM."""
    m67 = load_summary_map("reports/phase5/eval_test_frozen_67/summary.tsv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: All models on test_frozen (67)
    order = [
        ("abrefine_epoch06", "Legacy-AB-e06 (无护栏)", "#C84B31"),
        ("v3_epoch49", "Legacy-V3-e49 (旧基线)", "#E07A5F"),
        ("input", "Raw-Protenix (输入基线)", GRAY),
        ("torchmd_control", "TorchMD-Net (l=1 对照)", "#8D99AE"),
        ("abrefine_1step", "ABRefine-RNA 1-step (0.23s)", "#4A7FB5"),
        ("raw_openmm", "Raw + OpenMM OL3 (3.59s)", AMBER),
        ("abrefine_2step", "ABRefine-RNA 2-step (纯神经 0.35s)", GREEN),
        ("abrefine_aug_2step_openmm", "ABRefine-Aug 2-step+OpenMM", TEAL),
        ("abrefine_1step_openmm", "ABRefine-RNA 1-step+OpenMM (总冠军)", NAVY),
    ]
    labels = [x[1] for x in order]
    vals = [float(m67[x[0]]["lddt"]["after_mean"]) for x in order]
    cols = [x[2] for x in order]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, height=0.62, color=cols, edgecolor="white", linewidth=0.8)
    ax1.axvline(0.6656, color=GRAY, linestyle="--", linewidth=1.1, alpha=0.9)
    ax1.axvline(0.6843, color=AMBER, linestyle=":", linewidth=1.3, alpha=0.9)

    for bar, (key, _, _), v in zip(bars, order, vals):
        r = m67[key]["lddt"]
        viol = f"V={r['clashes_med']}/{r['bonds_med']}/{r['angles_med']}"
        if key == "input":
            txt = f"{v:.4f} ({viol})"
        elif key in ("abrefine_epoch06", "v3_epoch49"):
            txt = f"{v:.4f} ({viol})"
        else:
            d = v - 0.6656
            txt = f"{v:.4f} ({d:+.4f}, {viol})"
        ax1.text(v + 0.008, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=8.1,
                 fontweight="bold" if key in ("abrefine_2step", "abrefine_1step_openmm") else "normal",
                 color=NAVY if key == "abrefine_1step_openmm" else (GREEN if key == "abrefine_2step" else "#222831"))

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 0.96)
    ax1.set_xlabel("OpenStructure 2.8.0 默认 lDDT（独立冻结测试集 test_frozen, n=67）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title("A. 独立冻结测试集全模型总榜（含历史基线与立体化学违例）", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Multi-metric comparison vs Input (Raw+OpenMM vs ABRefine 2-step vs ABRefine 1-step+OpenMM)
    metrics = [
        ("lddt", "ΔlDDT\n(×100)", 100.0),
        ("lddt_no_stereo", "ΔlDDT_ns\n(×1000)", 1000.0),
        ("c3_rmsd", "ΔC3'↓\n(×100 Å)", 100.0),
        ("all_atom_rmsd", "ΔAA↓\n(×100 Å)", 100.0),
        ("gdt_ts", "ΔGDT-TS\n(×1000)", 1000.0),
    ]
    comp_models = [
        ("raw_openmm", "Raw + OpenMM OL3", AMBER),
        ("abrefine_2step", "ABRefine-RNA 2-step (纯神经)", GREEN),
        ("abrefine_1step_openmm", "ABRefine-RNA 1-step+OpenMM", NAVY),
    ]
    xm = np.arange(len(metrics))
    wm = 0.25
    for idx, (mk, lbl, col) in enumerate(comp_models):
        yvals = [float(m67[mk][met]["mean_improvement"]) * sc for met, _, sc in metrics]
        bars2 = ax2.bar(xm + (idx - 1) * wm, yvals, width=wm, label=lbl, color=col, edgecolor="white", linewidth=0.7)
        for b_obj, v in zip(bars2, yvals):
            off = 0.08 if v >= 0 else -0.10
            va = "bottom" if v >= 0 else "top"
            ax2.text(b_obj.get_x() + b_obj.get_width() / 2, v + off, f"{v:+.2f}",
                     ha="center", va=va, fontsize=6.6, fontweight="bold" if mk != "raw_openmm" else "normal",
                     color=col if mk != "raw_openmm" else "#8A4B00")

    ax2.axhline(0.0, color="#222831", linewidth=1.0)
    # Significance badges for Head-to-Head 1step+OpenMM vs Raw+OpenMM
    sig_notes = ["vs OMM\np=9.8e-4", "vs OMM\np=5.2e-6", "vs OMM\np=1.1e-4", "vs OMM\np=9.8e-9", "vs OMM\np=0.069"]
    for i, sn in enumerate(sig_notes):
        ax2.text(i, 3.08, sn, ha="center", va="top", fontsize=7.0, color=NAVY,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#EBF2FA", edgecolor=TEAL, lw=0.6))

    ax2.set_xticks(xm)
    ax2.set_xticklabels([x[1] for x in metrics], fontsize=8.8)
    ax2.set_ylim(-0.75, 3.55)
    ax2.set_ylabel("相对 Raw-Protenix 的标准化改善量（正 = 更好）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_title("B. 相对纯物理力场 Raw+OpenMM 的多维配对统计优势", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.94)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    plt.savefig(OUT_DIR / "Fig1_phase5_test_frozen_main.png", bbox_inches="tight")
    plt.close(fig)


def fig2_stratified_stem_loop() -> None:
    """Fig 2: Length-stratified, Input-RMSD-stratified & Stem-vs-Loop gains on test_frozen (67)."""
    st = load_strat_map("reports/phase5/eval_test_frozen_67/stratified.tsv")
    sl_path = Path("reports/phase5/stem_loop_summary.json")
    sl = json.load(open(sl_path)) if sl_path.is_file() else None

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.7), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    fig.patch.set_facecolor("white")

    models = [
        ("raw_openmm", "Raw + OpenMM OL3", AMBER),
        ("abrefine_2step", "ABRefine 2-step (纯神经)", GREEN),
        ("abrefine_1step_openmm", "ABRefine 1-step+OpenMM", NAVY),
    ]

    # Panel A: Length bins ΔlDDT
    lbins = ["len:<=50", "len:51-100", "len:101-200", "len:>200"]
    llbls = ["<=50 nt\n(n=23)", "51–100\n(n=18)", "101–200\n(n=7)", ">200 nt\n(n=19)"]
    x1 = np.arange(len(lbins))
    w = 0.25
    for i, (m, lbl, col) in enumerate(models):
        vals = [float(st[m][b]["lddt"]["mean_improvement"]) for b in lbins]
        bars = ax1.bar(x1 + (i - 1) * w, vals, width=w, label=lbl, color=col, edgecolor="white", lw=0.6)
        for b_obj, v in zip(bars, vals):
            ax1.text(b_obj.get_x() + b_obj.get_width() / 2, v + 0.0008, f"+{v:.3f}",
                     ha="center", va="bottom", fontsize=6.6, rotation=90, color="#222831")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(llbls, fontsize=8.4)
    ax1.set_ylim(0, 0.045)
    ax1.set_ylabel("OST 默认 lDDT 增益（ΔlDDT）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.set_title("A. 按序列长度分层（长链 >200 nt 增益最高）", fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Input RMSD bins ΔC3' RMSD improvement (positive = better)
    rbins = ["in_rmsd:<2A", "in_rmsd:2-5A", "in_rmsd:5-10A", "in_rmsd:>=10A"]
    rlbls = ["<2 Å\n(n=4)", "2–5 Å\n(n=27)", "5–10 Å\n(n=15)", ">=10 Å\n(n=21)"]
    x2 = np.arange(len(rbins))
    for i, (m, lbl, col) in enumerate(models):
        vals = [float(st[m][b]["c3_rmsd"]["mean_improvement"]) for b in rbins]
        bars = ax2.bar(x2 + (i - 1) * w, vals, width=w, label=lbl, color=col, edgecolor="white", lw=0.6)
        for b_obj, v in zip(bars, vals):
            ax2.text(b_obj.get_x() + b_obj.get_width() / 2, v + 0.0014, f"+{v:.3f}",
                     ha="center", va="bottom", fontsize=6.6, rotation=90, color="#222831")
    ax2.axhline(0.0, color="#222831", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rlbls, fontsize=8.4)
    ax2.set_ylim(-0.005, 0.078)
    ax2.set_ylabel("C3' RMSD 改善量（Å，正 = 误差降低）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("B. 按输入质量分层（全区间正改善，含 <2 Å）", fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Stem vs Loop C3' RMSD improvement (positive = RMSD decreased)
    x3 = np.arange(2)
    regions = ["stem", "loop"]
    reg_lbls = ["Stem 碱基配对区\n(双螺旋骨架)", "Loop 未配对环区\n(高柔性构象)"]
    for i, (m, lbl, col) in enumerate(models):
        if sl and sl.get("n_targets", 0) > 0:
            vals = [-float(sl["models"][m][r]["delta_rmsd"]) for r in regions]
        else:
            vals = [0.0, 0.0]
        bars = ax3.bar(x3 + (i - 1) * w, vals, width=w, label=lbl, color=col, edgecolor="white", lw=0.6)
        for b_obj, v in zip(bars, vals):
            off = 0.0008 if v >= 0 else -0.0012
            va = "bottom" if v >= 0 else "top"
            ax3.text(b_obj.get_x() + b_obj.get_width() / 2, v + off, f"{v:+.3f}",
                     ha="center", va=va, fontsize=7.0, fontweight="bold" if m != "raw_openmm" else "normal", color="#222831")
    ax3.axhline(0.0, color="#222831", linewidth=0.9)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(reg_lbls, fontsize=8.5)
    ymax = max(0.028, ax3.get_ylim()[1] * 1.22)
    ax3.set_ylim(min(-0.004, ax3.get_ylim()[0]), ymax)
    ax3.set_ylabel("局部 C3' RMSD 降幅（Å，正 = 更好）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax3.set_title("C. Stem 配对区 vs Loop 环区改善对比", fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.set_facecolor(BG)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.2)
    plt.savefig(OUT_DIR / "Fig2_phase5_stratified_stem_loop.png", bbox_inches="tight")
    plt.close(fig)


def fig3_foldbench15() -> None:
    """Fig 3: FoldBench 15/15 cross-predictor OOD generalization (per-target + summary)."""
    fb_man = {r["pdb_id"].upper(): r for r in csv.DictReader(open("data_manifests/foldbench_15.tsv"), delimiter="\t")}
    rows = list(csv.DictReader(open("reports/phase5/eval_foldbench_15/per_target.tsv"), delimiter="\t"))
    m_fb = load_summary_map("reports/phase5/eval_foldbench_15/summary.tsv")

    by_t = {}
    for r in rows:
        by_t.setdefault(r["pdb_id"], {})[r["model"]] = r

    items = []
    for pid, d in by_t.items():
        ood = fb_man.get(pid, {}).get("in_data_pt_v2", "") == "none"
        inp = float(d["input"]["lddt"])
        omm = float(d["raw_openmm"]["lddt"]) - inp
        s2 = float(d["abrefine_2step"]["lddt"]) - inp
        s1o = float(d["abrefine_1step_openmm"]["lddt"]) - inp
        items.append((pid, ood, omm, s2, s1o))
    items.sort(key=lambda x: -x[4])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.45, 0.92]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(items))
    w = 0.26
    ax1.bar(x - w, [it[2] for it in items], width=w, label="Raw + OpenMM OL3", color=AMBER, edgecolor="white", lw=0.5)
    ax1.bar(x, [it[3] for it in items], width=w, label="ABRefine 2-step (纯神经 0.38s)", color=GREEN, edgecolor="white", lw=0.5)
    ax1.bar(x + w, [it[4] for it in items], width=w, label="ABRefine 1-step+OpenMM (2.0s)", color=NAVY, edgecolor="white", lw=0.5)

    ax1.axhline(0.0, color="#222831", linewidth=0.9)
    xlbls = [f"{it[0]}\n[OOD]" if it[1] else it[0] for it in items]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlbls, fontsize=8.0, rotation=32, ha="right")
    for tick, it in zip(ax1.get_xticklabels(), items):
        if it[1]:
            tick.set_color(CORAL)
            tick.set_fontweight("bold")

    ax1.set_ylim(-0.026, 0.105)
    ax1.set_ylabel("单靶标 OST 默认 lDDT 增益（ΔlDDT）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title("A. FoldBench 全部 15 条单链 RNA 逐靶标 ΔlDDT（红标 OOD 6/6 全胜）", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.94)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Summary comparison on FoldBench 15
    sum_order = [
        ("input", "Raw-Protenix\n(输入)", GRAY, "基线"),
        ("raw_openmm", "Raw+OpenMM\n(2.89s)", AMBER, "p=0.076 NS"),
        ("abrefine_1step", "ABRefine\n1-step\n(0.23s)", "#4A7FB5", "p=1.9e-3*"),
        ("abrefine_2step", "ABRefine\n2-step\n(0.38s)", GREEN, "p=2.2e-3*"),
        ("abrefine_aug_2step", "ABRefine-Aug\n2-step\n(0.38s)", TEAL, "p=2.1e-3*"),
        ("abrefine_1step_openmm", "ABRefine\n1s+OMM\n(2.0s)", NAVY, "p=3.2e-3**"),
    ]
    xs = np.arange(len(sum_order))
    svals = [float(m_fb[k]["lddt"]["after_mean"]) for k, _, _, _ in sum_order]
    scols = [c for _, _, c, _ in sum_order]
    bars = ax2.bar(xs, svals, width=0.58, color=scols, edgecolor="white", lw=0.8)
    ax2.axhline(0.5911, color=GRAY, linestyle="--", lw=1.0)
    ax2.axhline(0.6176, color=AMBER, linestyle=":", lw=1.2)
    for b_obj, (k, _, _, ptxt), v in zip(bars, sum_order, svals):
        d = v - 0.5911
        lbl_v = f"{v:.4f}\n({d:+.4f})\n{ptxt}" if k != "input" else f"{v:.4f}\n(基线)"
        ax2.text(b_obj.get_x() + b_obj.get_width() / 2, v + 0.0018, lbl_v,
                 ha="center", va="bottom", fontsize=7.2,
                 fontweight="bold" if k in ("abrefine_2step", "abrefine_1step_openmm") else "normal",
                 color=NAVY if k == "abrefine_1step_openmm" else "#222831")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([x[1] for x in sum_order], fontsize=7.6)
    ax2.set_ylim(0.575, 0.646)
    ax2.set_ylabel("平均 OST 默认 lDDT（n=15）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_title("B. FoldBench (15/15) 零预处理直接精修总评", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.3)
    plt.savefig(OUT_DIR / "Fig3_phase5_foldbench15.png", bbox_inches="tight")
    plt.close(fig)


def fig4_roadmap_evolution() -> None:
    """Fig 4: End-to-end Phase 0 -> Phase 5 lDDT & stereochemical violation evolution."""
    stages = [
        "P0: Legacy\nAB-e06",
        "P0: Legacy\nV3-e49",
        "P2: Shift\nτ=0.8+RB",
        "P2: Flat-RB\n+Dist (V3)",
        "P3: 纯3D几何\n(1-step)",
        "P4: 阻尼\n2-step纯神经",
        "P4: 1-step\n+OpenMM",
    ]
    val_lddt = [0.0042, 0.2016, 0.4219, 0.6134, 0.6227, 0.6308, 0.6356]
    viol_sum = [495 + 548 + 331, 223 + 292 + 222, 3 + 0 + 12, 1 + 0 + 1, 0 + 0 + 1, 0, 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(stages))
    ax1_r = ax1.twinx()

    b = ax1_r.bar(x, viol_sum, width=0.45, color="#F4A261", alpha=0.42, label="中位立体化学违例总数 (clash+bond+angle, 右轴)")
    l = ax1.plot(x, val_lddt, "-o", color=NAVY, linewidth=2.6, markersize=8.0, label="val_clean (69) OST 默认 lDDT (左轴)", zorder=5)
    ax1.axhline(0.6106, color=GRAY, linestyle="--", linewidth=1.2, label="Raw-Protenix 输入基线 (0.6106)")
    ax1.axhline(0.6251, color=AMBER, linestyle=":", linewidth=1.4, label="Raw + OpenMM OL3 (0.6251)")

    for xi, (lv, vv) in enumerate(zip(val_lddt, viol_sum)):
        ax1.text(xi, lv + 0.025, f"{lv:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)
        if vv > 0:
            ax1_r.text(xi, vv + 25, f"V={vv}", ha="center", va="bottom", fontsize=7.4, color="#A85A17")
        else:
            ax1_r.text(xi, 18, "V=0!", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.1)
    ax1.set_ylim(0.0, 0.76)
    ax1_r.set_ylim(0, 1650)
    ax1.set_ylabel("OST 默认 lDDT（左轴）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1_r.set_ylabel("中位立体化学违例总数（右轴）", fontsize=9.5, fontweight="bold", color="#A85A17")
    ax1.set_title("A. Phase 0 → Phase 4 演进轨迹：从立体化学崩塌到 0/0/0 违例 SOTA", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=7.5, framealpha=0.93)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)

    # Right: Cross-benchmark consistency across all 4 frozen splits
    splits = ["val_clean\n(n=69)", "test_frozen\n(n=67)", "test_clean65\n(n=65)", "foldbench_15\n(n=15, 6 OOD)"]
    in_v = [0.6106, 0.6656, 0.6635, 0.5911]
    omm_v = [0.6251, 0.6843, 0.6824, 0.6176]
    s2_v = [0.6308, 0.6863, 0.6841, 0.6197]
    s1o_v = [0.6356, 0.6899, 0.6881, 0.6287]

    xs = np.arange(len(splits))
    ws = 0.19
    ax2.bar(xs - 1.5 * ws, in_v, width=ws, label="Raw-Protenix (输入)", color=GRAY, edgecolor="white", lw=0.6)
    ax2.bar(xs - 0.5 * ws, omm_v, width=ws, label="Raw + OpenMM OL3", color=AMBER, edgecolor="white", lw=0.6)
    ax2.bar(xs + 0.5 * ws, s2_v, width=ws, label="ABRefine 2-step (纯神经)", color=GREEN, edgecolor="white", lw=0.6)
    bars_top = ax2.bar(xs + 1.5 * ws, s1o_v, width=ws, label="ABRefine 1-step+OpenMM", color=NAVY, edgecolor="white", lw=0.6)

    for i, (b_obj, v_top, v_in) in enumerate(zip(bars_top, s1o_v, in_v)):
        ax2.text(b_obj.get_x() + b_obj.get_width() / 2, v_top + 0.0025, f"+{v_top - v_in:.3f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=NAVY)

    ax2.set_xticks(xs)
    ax2.set_xticklabels(splits, fontsize=8.5)
    ax2.set_ylim(0.56, 0.738)
    ax2.set_ylabel("OST 默认 lDDT", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_title("B. 四大基准一致大胜：开发集 → 冻结终测 → OOD 跨预测器", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.94)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.3)
    plt.savefig(OUT_DIR / "Fig4_phase5_roadmap_evolution.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_test_frozen_main()
    fig2_stratified_stem_loop()
    fig3_foldbench15()
    fig4_roadmap_evolution()
    print("Saved 4 Phase 5 figures to", OUT_DIR)
