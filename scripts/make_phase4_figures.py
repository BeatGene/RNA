#!/usr/bin/env python3
"""Generate publication-grade 300-DPI figures for Phase 4 (Iterative Inference, Long-Chain Aug & Val Champion Lock-in)."""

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

OUT_DIR = Path("reports/phase4/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#1F7A8C"
CORAL = "#D62828"
AMBER = "#D97706"
GREEN = "#1E7E62"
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


def fig1_iterative_pareto() -> None:
    """Fig 1: Multi-step damped iterative inference vs single-step & OpenMM Pareto frontier on val_clean (69)."""
    m_probe = load_summary_map("reports/phase4/eval_iterative_probe/summary.tsv")
    m_final = load_summary_map("reports/phase4/eval_final_val_select/summary.tsv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Step-schedule comparison (RNA-FM 1/2/3-step + Geom10 1/2-step + OpenMM)
    labels = [
        "Raw-Protenix\n(Input)",
        "Raw + OpenMM\n(3.59 s)",
        "RNA-FM\n1-step (0.18 s)",
        "RNA-FM 2-step\nfull [1,1] (0.36 s)",
        "RNA-FM 2-step\ndamp [1,0.5] (0.36 s)",
        "RNA-FM 3-step\ndamp [1,0.5,0.25]",
        "Geom10 1-step\n(0.18 s)",
        "Geom10 2-step\ndamp [1,0.5] (0.35 s)",
        "Geom10 1-step\n+OpenMM (2.1 s)",
    ]
    lddts = [
        0.6106,
        0.6251,
        0.6237,
        float(m_probe["rnafm_2step_full"]["lddt"]["after_mean"]),
        float(m_probe["rnafm_2step_damp"]["lddt"]["after_mean"]),
        float(m_probe["rnafm_3step_damp"]["lddt"]["after_mean"]),
        float(m_final["geom10_1step"]["lddt"]["after_mean"]),
        float(m_final["geom10_2step"]["lddt"]["after_mean"]),
        float(m_final["geom10_1step_openmm"]["lddt"]["after_mean"]),
    ]
    colors = [GRAY, AMBER, "#7BAFD4", "#8DB4AD", TEAL, "#5A939E", "#4A7FB5", GREEN, NAVY]

    y = np.arange(len(labels))
    bars = ax1.barh(y, lddts, height=0.62, color=colors, edgecolor="white", linewidth=0.8)
    ax1.axvline(0.6106, color=GRAY, linestyle="--", linewidth=1.1, alpha=0.9, label="Raw-Protenix (0.6106)")
    ax1.axvline(0.6251, color=AMBER, linestyle=":", linewidth=1.4, alpha=0.95, label="Raw + OpenMM OL3 (0.6251)")

    for bar, v in zip(bars, lddts):
        delta = v - 0.6106
        txt = f"{v:.4f}" if abs(delta) < 1e-6 else f"{v:.4f} ({delta:+.4f})"
        ax1.text(v + 0.0008, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=8.8, fontweight="bold" if v >= 0.630 else "normal",
                 color=NAVY if v >= 0.630 else "#222831")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.600, 0.653)
    ax1.set_xlabel("OpenStructure 2.8.0 默认 lDDT（val_clean, n=69）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("A. 阻尼多步迭代策略对比（纯神经 2-step 超越力场驰豫）", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Accuracy vs Latency Pareto frontier (log-x) with zero-overlap callout boxes
    pts = [
        ("Raw-Protenix", 0.05, 0.6106, GRAY, "s", (8, -6)),
        ("Geom10 1-step (纯神经)", 0.18, float(m_final["geom10_1step"]["lddt"]["after_mean"]), "#4A7FB5", "o", (-4, -34)),
        ("GeomAug 1-step (纯神经)", 0.18, float(m_final["geom_aug_1step"]["lddt"]["after_mean"]), TEAL, "o", (-62, 12)),
        ("Geom10 2-step (纯神经冠军)", 0.355, float(m_final["geom10_2step"]["lddt"]["after_mean"]), GREEN, "*", (-92, 16)),
        ("GeomAug 2-step (纯神经)", 0.355, float(m_final["geom_aug_2step"]["lddt"]["after_mean"]), "#2B9348", "D", (12, -16)),
        ("Raw + OpenMM (3.59 s)", 3.59, 0.6251, AMBER, "^", (-112, -32)),
        ("GeomAug 2-step+OpenMM", 2.48, float(m_final["geom_aug_2step_openmm"]["lddt"]["after_mean"]), "#4D6A94", "D", (-82, -34)),
        ("Geom10 1-step+OpenMM (总冠军)", 2.10, float(m_final["geom10_1step_openmm"]["lddt"]["after_mean"]), NAVY, "*", (-150, 10)),
    ]

    # Pareto curve
    pareto_x = [0.18, 0.355, 2.10]
    pareto_y = [
        float(m_final["geom_aug_1step"]["lddt"]["after_mean"]),
        float(m_final["geom10_2step"]["lddt"]["after_mean"]),
        float(m_final["geom10_1step_openmm"]["lddt"]["after_mean"]),
    ]
    ax2.plot(pareto_x, pareto_y, color=NAVY, linestyle="--", linewidth=1.6, alpha=0.65, label="Pareto 帕累托前沿")

    for name, tx, ty, col, mk, offset in pts:
        sz = 200 if mk == "*" else 85
        ax2.scatter([tx], [ty], s=sz, color=col, marker=mk, edgecolors="white", linewidth=1.0, zorder=5)
        ax2.annotate(
            f"{name}\n{ty:.4f}",
            xy=(tx, ty),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if mk == "*" else "normal",
            color=col if mk == "*" else "#222831",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92, lw=0.7),
        )

    ax2.axhline(0.6251, color=AMBER, linestyle=":", linewidth=1.2, alpha=0.85)
    ax2.annotate("10× 提速且超越力场", xy=(0.355, 0.6308), xytext=(0.68, 0.6155),
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4, connectionstyle="arc3,rad=-0.15"),
                 fontsize=8.3, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F6F1", edgecolor=GREEN, lw=0.7))

    ax2.set_xscale("log")
    ax2.set_xlim(0.04, 6.8)
    ax2.set_ylim(0.608, 0.641)
    ax2.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
    ax2.set_xticklabels(["0.05s", "0.1s", "0.2s", "0.5s", "1s", "2s", "4s"], fontsize=8.8)
    ax2.set_xlabel("单条 RNA 平均推理耗时（秒，对数坐标）", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_ylabel("OST 默认 lDDT", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("B. 精度–延迟帕累托前沿（双部署模式）", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.legend(loc="lower right", fontsize=8.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    plt.savefig(OUT_DIR / "Fig1_phase4_iterative_pareto.png", bbox_inches="tight")
    plt.close(fig)


def fig2_longchain_aug_stratified() -> None:
    """Fig 2: Phase 4.2 long-chain OpenMM decoy augmentation & length-stratified gains on val_clean (69)."""
    st = load_strat_map("reports/phase4/eval_final_val_select/stratified.tsv")

    bins = ["len:<=50", "len:51-100", "len:101-200", "len:>200"]
    bin_labels = ["<=50 nt\n(n=36)", "51–100 nt\n(n=13)", "101–200 nt\n(n=12)", ">200 nt\n(n=8)"]

    models = [
        ("geom10_1step", "Geom10 1-step", "#7BAFD4"),
        ("geom_aug_1step", "GeomAug 1-step (长链增强)", TEAL),
        ("geom10_2step", "Geom10 2-step (纯神经)", GREEN),
        ("geom10_1step_openmm", "Geom10 1-step+OpenMM", NAVY),
        ("geom_aug_2step_openmm", "GeomAug 2-step+OpenMM", AMBER),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.patch.set_facecolor("white")

    x = np.arange(len(bins))
    w = 0.155
    for idx, (m, lbl, col) in enumerate(models):
        vals = [float(st[m][b]["lddt"]["mean_improvement"]) for b in bins]
        bars = ax1.bar(x + (idx - 2) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        if m in ("geom10_2step", "geom10_1step_openmm", "geom_aug_2step_openmm"):
            for b_obj, v in zip(bars, vals):
                ax1.text(b_obj.get_x() + b_obj.get_width() / 2, v + 0.0008, f"+{v:.3f}",
                         ha="center", va="bottom", fontsize=7.0, rotation=90, color=NAVY, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bin_labels, fontsize=9.2)
    ax1.set_ylim(0, 0.048)
    ax1.set_ylabel("OST 默认 lDDT 平均增益（ΔlDDT）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("A. 按 RNA 序列长度分层的 ΔlDDT 增益（长链收益最高）", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    ax1.legend(loc="upper left", fontsize=8.0, ncol=1, framealpha=0.92)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Input RMSD stratified ΔlDDT + ΔC3' RMSD (<2A protection highlight)
    rbins = ["in_rmsd:<2A", "in_rmsd:2-5A", "in_rmsd:5-10A", "in_rmsd:>=10A"]
    rlabels = ["<2 Å\n(高质量, n=3)", "2–5 Å\n(中等, n=16)", "5–10 Å\n(困难, n=19)", ">=10 Å\n(拓扑偏差, n=31)"]

    c3_models = [
        ("geom10_2step", "Geom10 2-step (纯神经)", GREEN),
        ("geom10_1step_openmm", "Geom10 1-step+OpenMM", NAVY),
        ("geom_aug_2step", "GeomAug 2-step (纯神经)", TEAL),
        ("geom_aug_2step_openmm", "GeomAug 2-step+OpenMM", AMBER),
    ]
    xr = np.arange(len(rbins))
    wr = 0.19
    for idx, (m, lbl, col) in enumerate(c3_models):
        # mean_improvement for c3_rmsd is (before - after), so positive = RMSD decreased!
        vals = [float(st[m][b]["c3_rmsd"]["mean_improvement"]) for b in rbins]
        bars = ax2.bar(xr + (idx - 1.5) * wr, vals, width=wr, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b_obj, v in zip(bars, vals):
            off = 0.0012 if v >= 0 else -0.0014
            va = "bottom" if v >= 0 else "top"
            ax2.text(b_obj.get_x() + b_obj.get_width() / 2, v + off, f"{v:+.3f}",
                     ha="center", va=va, fontsize=6.4, rotation=90 if abs(v) > 0.0005 else 0, color="#222831")

    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.axhline(-0.020, color=CORAL, linestyle="--", linewidth=1.2, label="回退红线（−0.020 Å）")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(rlabels, fontsize=9.0)
    ax2.set_ylim(-0.024, 0.050)
    ax2.set_ylabel("C3' RMSD 改善量（Å，正值 = 误差下降）", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("B. 按输入质量分层的 C3' RMSD 改善与 <2 Å 安全边界", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    plt.savefig(OUT_DIR / "Fig2_phase4_longchain_stratified.png", bbox_inches="tight")
    plt.close(fig)


def fig3_val_champion_lockin() -> None:
    """Fig 3: Geom10 training trajectory (10 epochs) & final val_clean champion lock-in scorecard."""
    hist10 = json.load(open("reports/phase4/geom_only_10ep_metrics_history.json"))
    m_final = load_summary_map("reports/phase4/eval_final_val_select/summary.tsv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("white")

    # Left: 10-epoch training curve (OST val lDDT & lDDT_ns at even epochs + val ΔRMSD every epoch)
    eps_all = [h["epoch"] for h in hist10]
    val_drmsd = [h["val_delta_rmsd"] for h in hist10]
    ost_eps = [h["epoch"] for h in hist10 if "ost_lddt" in h]
    val_lddt = [h["ost_lddt"] for h in hist10 if "ost_lddt" in h]
    val_ns = [h["ost_lddt_ns"] for h in hist10 if "ost_lddt" in h]

    l1 = ax1.plot(ost_eps, val_lddt, "-o", color=NAVY, linewidth=2.3, markersize=7.0, label="OST 默认 lDDT (1-step)")
    l2 = ax1.plot(ost_eps, val_ns, "--s", color=TEAL, linewidth=1.9, markersize=6.0, label="OST lDDT_no_stereo")
    l3 = ax1.axhline(0.6106, color=GRAY, linestyle=":", linewidth=1.2, label="Raw-Protenix 基线 (0.6106)")

    best_idx = int(np.argmax(val_lddt))
    best_ep = ost_eps[best_idx]
    best_v = val_lddt[best_idx]
    ax1.scatter([best_ep], [best_v], s=210, color=CORAL, marker="*", zorder=6)
    ax1.annotate(f"OST 早停锁定 EP {best_ep:02d}\nlDDT={best_v:.4f}, ns=0.6451\n<2Å = −0.0013 Å",
                 xy=(best_ep, best_v), xytext=(best_ep - 2.9, best_v + 0.0075),
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.4),
                 fontsize=8.2, fontweight="bold", color=CORAL,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=CORAL, alpha=0.92, lw=0.8))

    ax1_r = ax1.twinx()
    l4 = ax1_r.plot(eps_all, val_drmsd, ":^", color=AMBER, linewidth=1.7, markersize=5.0, alpha=0.85, label="验证集全原子 ΔRMSD↓ (Å)")
    ax1_r.set_ylabel("全原子 ΔRMSD 降幅（Å，右轴）", fontsize=9.5, fontweight="bold", color=AMBER)
    ax1_r.tick_params(axis="y", labelcolor=AMBER)
    ax1_r.set_ylim(0.0, 0.062)
    ax1_r.spines["top"].set_visible(False)

    ax1.set_xticks(eps_all)
    ax1.set_ylim(0.606, 0.651)
    ax1.set_xlabel("训练轮次（Epoch，余弦退火 10 ep）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("val_clean (n=69) OST 评分（左轴）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("A. 纯 3D 几何模型（Geom10）收敛轨迹与 OST 早停锁定", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_facecolor(BG)
    lines = l1 + l2 + [l3] + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.8, framealpha=0.92)
    ax1.spines["top"].set_visible(False)

    # Right: Multi-metric normalized improvement comparison across final Phase 4 candidates
    cands = [
        ("Raw+OpenMM", 0.0145, -0.0001, -0.0040, 0.0080, 0.0020, AMBER),
        ("GeomAug 1-step",
         float(m_final["geom_aug_1step"]["lddt"]["mean_improvement"]),
         float(m_final["geom_aug_1step"]["lddt_no_stereo"]["mean_improvement"]),
         float(m_final["geom_aug_1step"]["c3_rmsd"]["mean_improvement"]),
         float(m_final["geom_aug_1step"]["all_atom_rmsd"]["mean_improvement"]),
         float(m_final["geom_aug_1step"]["tm_score"]["mean_improvement"]),
         TEAL),
        ("GeomAug 2-step+OMM",
         float(m_final["geom_aug_2step_openmm"]["lddt"]["mean_improvement"]),
         float(m_final["geom_aug_2step_openmm"]["lddt_no_stereo"]["mean_improvement"]),
         float(m_final["geom_aug_2step_openmm"]["c3_rmsd"]["mean_improvement"]),
         float(m_final["geom_aug_2step_openmm"]["all_atom_rmsd"]["mean_improvement"]),
         float(m_final["geom_aug_2step_openmm"]["tm_score"]["mean_improvement"]),
         "#4D6A94"),
        ("Geom10 2-step (纯神经锁定)",
         float(m_final["geom10_2step"]["lddt"]["mean_improvement"]),
         float(m_final["geom10_2step"]["lddt_no_stereo"]["mean_improvement"]),
         float(m_final["geom10_2step"]["c3_rmsd"]["mean_improvement"]),
         float(m_final["geom10_2step"]["all_atom_rmsd"]["mean_improvement"]),
         float(m_final["geom10_2step"]["tm_score"]["mean_improvement"]),
         GREEN),
        ("Geom10 1-step+OMM (总冠军锁定)",
         float(m_final["geom10_1step_openmm"]["lddt"]["mean_improvement"]),
         float(m_final["geom10_1step_openmm"]["lddt_no_stereo"]["mean_improvement"]),
         float(m_final["geom10_1step_openmm"]["c3_rmsd"]["mean_improvement"]),
         float(m_final["geom10_1step_openmm"]["all_atom_rmsd"]["mean_improvement"]),
         float(m_final["geom10_1step_openmm"]["tm_score"]["mean_improvement"]),
         NAVY),
    ]

    metrics_lbl = ["ΔlDDT\n(×100)", "ΔlDDT_ns\n(×1000)", "ΔC3'↓\n(×100 Å)", "ΔAA↓\n(×100 Å)", "ΔTM\n(×1000)"]
    scales = [100.0, 1000.0, 100.0, 100.0, 1000.0]

    xm = np.arange(len(metrics_lbl))
    wm = 0.155
    for idx, (lbl, d_l, d_ns, d_c3, d_aa, d_tm, col) in enumerate(cands):
        vals = [d_l * scales[0], d_ns * scales[1], d_c3 * scales[2], d_aa * scales[3], d_tm * scales[4]]
        ax2.bar(xm + (idx - 2) * wm, vals, width=wm, label=lbl, color=col, edgecolor="white", linewidth=0.6)

    ax2.axhline(0.0, color="#333333", linewidth=1.0)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.8)
    ax2.set_ylim(-0.65, 5.15)
    ax2.set_ylabel("标准化改善幅度（全正 = 全面领先）", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("B. Phase 4 最终候选模型多维指标锁定（val_clean, n=69）", fontsize=11, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_facecolor(BG)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.5, framealpha=0.94)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.4)
    plt.savefig(OUT_DIR / "Fig3_phase4_val_champion_lockin.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_iterative_pareto()
    fig2_longchain_aug_stratified()
    fig3_val_champion_lockin()
    print("Saved 3 Phase 4 figures to", OUT_DIR)
