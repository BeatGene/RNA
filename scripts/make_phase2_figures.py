#!/usr/bin/env python3
"""Generate 300-DPI publication-quality figures for Phase 2 group-meeting PPTX."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path("reports/phase2/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR = Path("reports/phase2/runs_metrics")

# Consistent academic color palette matching Phase 0 & Phase 1
C_NAVY = "#1B365D"
C_TEAL = "#1F7A8C"
C_BLUE = "#3A86FF"
C_CORAL = "#E63946"
C_AMBER = "#F4A261"
C_GRAY = "#6C757D"
C_GREEN = "#2A9D8F"
C_LIGHT = "#F4F6F9"


def fig1_paradigm_matrix() -> None:
    """Fig 1: Phase 2 R1 vs R2 vs R3 showdown on val_clean (69 PDBs)."""
    models = [
        "Raw-Protenix\n(输入基线)",
        "Raw+OpenMM\n(R3纯物理)",
        "R2-V3-ep04\n(骨架无松弛)",
        "R2-V3-ep04\n+OpenMM",
        "R2-V3-ep12\n+OpenMM",
        "R1-V3-ep02\n(全原子无松弛)",
        "R1-V3-ep02\n+OpenMM",
    ]
    lddt = [0.6106, 0.6251, 0.5859, 0.6197, 0.5667, 0.6134, 0.6292]
    lddt_ns = [0.6426, 0.6425, 0.6428, 0.6427, 0.6272, 0.6447, 0.6442]
    c3_imp = [0.0, 0.0068, 0.0418, 0.0429, 0.1472, 0.0289, 0.0282]
    aa_imp = [0.0, -0.0032, 0.0602, 0.0531, 0.1475, 0.0466, 0.0362]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(models))
    w = 0.36
    colors_l = [C_GRAY, C_AMBER, "#8ECAE6", "#5E9ED6", "#9DB4C0", C_TEAL, C_NAVY]
    bars1 = ax1.bar(x - w / 2, lddt, width=w, color=colors_l, edgecolor="white", linewidth=0.8, label="OST 默认 lDDT（含立体化学过滤）")
    bars2 = ax1.bar(x + w / 2, lddt_ns, width=w, color=colors_l, alpha=0.42, edgecolor="#333333", linewidth=0.8, hatch="//", label="OST lDDT_no_stereo（纯距离精度）")

    ax1.axhline(0.6106, color=C_GRAY, linestyle="--", linewidth=1.1, alpha=0.85, label="Raw-Protenix lDDT (0.6106)")
    ax1.axhline(0.6251, color=C_AMBER, linestyle=":", linewidth=1.4, alpha=0.95, label="Raw+OpenMM lDDT (0.6251)")

    for b, val in zip(bars1, lddt):
        fw = "bold" if val >= 0.613 else "normal"
        col = C_NAVY if val >= 0.628 else ("#0D5C63" if val >= 0.613 else "#333333")
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.0025, f"{val:.4f}", ha="center", va="bottom", fontsize=7.4, fontweight=fw, color=col)
    for b, val in zip(bars2, lddt_ns):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.0025, f"{val:.4f}", ha="center", va="bottom", fontsize=7.0, color="#444444")

    ax1.set_ylim(0.54, 0.678)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.1)
    ax1.set_ylabel("OST 2.8.0 lDDT（越高越好）", fontsize=10, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 立体化学保真度与纯距离精度（val_clean, n=69）", fontsize=10.8, fontweight="bold", color=C_NAVY, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # Panel B: RMSD Improvement (positive = better)
    idx2 = np.arange(1, len(models))
    m2 = models[1:]
    c3_sub = c3_imp[1:]
    aa_sub = aa_imp[1:]
    x2 = np.arange(len(m2))
    b_c3 = ax2.bar(x2 - w / 2, c3_sub, width=w, color=C_TEAL, edgecolor="white", label="C3' RMSD 改善量 (Å, ↑)")
    b_aa = ax2.bar(x2 + w / 2, aa_sub, width=w, color=C_NAVY, edgecolor="white", label="All-atom RMSD 改善量 (Å, ↑)")
    ax2.axhline(0.0, color="#333333", linewidth=0.9)

    for b, val in zip(b_c3, c3_sub):
        va = "bottom" if val >= 0 else "top"
        off = 0.003 if val >= 0 else -0.004
        ax2.text(b.get_x() + b.get_width() / 2 - 0.04, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=7.4, color=C_TEAL, fontweight="bold")
    for b, val in zip(b_aa, aa_sub):
        va = "bottom" if val >= 0 else "top"
        off = 0.009 if abs(val - 0.1475) < 0.01 else (0.003 if val >= 0 else -0.004)
        ax2.text(b.get_x() + b.get_width() / 2 + 0.05, val + off, f"{val:+.3f}", ha="center", va=va, fontsize=7.4, color=C_NAVY, fontweight="bold")

    # Annotate <2A warning on R2-ep12 vs R1-ep02
    ax2.annotate("R2 缺乏碱基视觉\n<2Å 退化 +0.145Å\nlDDT 塌至 0.5667", xy=(3.0, 0.147), xytext=(1.55, 0.128),
                 fontsize=7.9, color=C_CORAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF0F0", edgecolor=C_CORAL, lw=0.8))
    ax2.annotate("R1+OpenMM:\np=8.1e-10 (C3')\np=4.4e-6 (lDDT)\n<2Å 改善 -0.008Å", xy=(5.0, 0.038), xytext=(3.75, 0.078),
                 fontsize=7.9, color=C_NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF4FA", edgecolor=C_NAVY, lw=0.8))

    ax2.set_ylim(-0.025, 0.180)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m2, fontsize=8.1)
    ax2.set_ylabel("相对输入 RMSD 下降量 (Å, 正值=改善)", fontsize=10, fontweight="bold", color=C_NAVY)
    ax2.set_title("B. 全局坐标精度增益对比（均达 p < 1e-7）", fontsize=10.8, fontweight="bold", color=C_NAVY, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    plt.tight_layout(w_pad=2.2)
    plt.savefig(OUT_DIR / "Fig1_phase2_paradigm_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_physics_audit_evolution() -> None:
    """Fig 2: V1 -> V2 -> V3 diagnostic audit and breakthrough evolution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.patch.set_facecolor("white")

    # Left panel: Gradient ratio audit (V2 tight RB w/ phantom angle 6 vs V3 Flat-Bottom guardrail)
    cats = ["坐标精修梯度\n||∇huber_vec||", "15Å 局部距离\n||∇(2.0·dist)||", "旧版 RB 假梯度\n(含假角6=109.5°)", "新版 Flat-Bottom\n干净输入梯度", "新版 Flat-Bottom\n畸变(+0.25Å)护栏"]
    grads = [0.0149, 0.0196, 0.6072, 0.1256, 0.9631]
    bar_cols = [C_TEAL, C_BLUE, C_CORAL, C_GREEN, C_NAVY]
    y = np.arange(len(cats))
    bars = ax1.barh(y, grads, height=0.56, color=bar_cols, edgecolor="white")
    for b, v in zip(bars, grads):
        note = ""
        if abs(v - 0.6072) < 1e-3:
            note = "  (41× 压制精修!)"
        elif abs(v - 0.1256) < 1e-3:
            note = "  (6·angle 降 54× 至 0.012)"
        elif abs(v - 0.9631) < 1e-3:
            note = "  (越界飙升 83× 护盘!)"
        ax1.text(v + 0.018, b.get_y() + b.get_height() / 2, f"{v:.4f}{note}", va="center", ha="left", fontsize=8.3,
                 fontweight="bold" if note else "normal", color=C_CORAL if "41×" in note else "#222222")

    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.48)
    ax1.set_xlabel("对 R2 坐标的反向传播梯度 L2 范数", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 物理梯度审计：定位假非键角 C4'-C1'-N 与 41× 梯度锁死", fontsize=10.3, fontweight="bold", color=C_NAVY, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Right panel: V1 -> V2 -> V3 three-generation R1 jump on val_clean
    stages = ["Raw-Protenix\n(输入)", "V1: R1 + Shift\n(τ=0.8 过冲)", "V2: R1 + Huber\n(旧紧RB+假角6)", "V3: R1 + Dist\n+Flat-Bottom", "V3: R1 + Dist\n+OpenMM OL3"]
    lddt_s = [0.6106, 0.4219, 0.4732, 0.6134, 0.6292]
    hq_d = [0.0, 1.1863, 0.0077, -0.0073, -0.0077]
    x2 = np.arange(len(stages))
    b2 = ax2.bar(x2, lddt_s, width=0.52, color=[C_GRAY, C_CORAL, C_AMBER, C_TEAL, C_NAVY], edgecolor="white")
    ax2.axhline(0.6106, color=C_GRAY, linestyle="--", linewidth=1.0)
    for b, v, hq in zip(b2, lddt_s, hq_d):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"lDDT={v:.4f}\n(<2Å:{hq:+.3f}Å)", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold" if v >= 0.613 else "normal",
                 color=C_NAVY if v >= 0.625 else (C_CORAL if v < 0.45 else "#222222"))

    ax2.set_ylim(0.35, 0.695)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(stages, fontsize=8.3)
    ax2.set_ylabel("OST 2.8.0 默认 lDDT（越高越好）", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax2.set_title("B. R1 三代诊断演进：从 0.4219 跃升至 0.6292 (+0.2073)", fontsize=10.3, fontweight="bold", color=C_NAVY, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(OUT_DIR / "Fig2_phase2_physics_audit_evolution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_pareto_tradeoff() -> None:
    """Fig 3: Displacement magnitude vs C3' RMSD gain & OST lDDT Pareto curves (R1 vs R2)."""
    r2_d = json.loads((METRICS_DIR / "m_phase2_r2_12A_v3_dist.json").read_text())
    r2_p = json.loads((METRICS_DIR / "m_phase2_r2_12A_v3_plddt.json").read_text())
    r1_d = json.loads((METRICS_DIR / "m_phase2_r1_6A_v3_dist.json").read_text())

    def extract_ost(hist):
        pts = [r for r in hist if "ost_lddt" in r]
        return (
            [r["val_pred_norm"] for r in pts],
            [r["ost_c3_imp"] for r in pts],
            [r["ost_lddt"] for r in pts],
            [r["ost_lddt_ns"] for r in pts],
            [r["epoch"] for r in pts],
        )

    n_r2d, c3_r2d, ld_r2d, ns_r2d, ep_r2d = extract_ost(r2_d)
    n_r2p, c3_r2p, ld_r2p, ns_r2p, ep_r2p = extract_ost(r2_p)
    n_r1, c3_r1, ld_r1, ns_r1, ep_r1 = extract_ost(r1_d)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: ||pred_disp|| vs C3' RMSD improvement
    ax1.plot(n_r2p, c3_r2p, "o-", color=C_AMBER, lw=2.2, ms=6.5, label="R2 (12Å, pLDDT) EP02→12")
    ax1.plot(n_r2d, c3_r2d, "s--", color="#5E9ED6", lw=1.8, ms=5.5, label="R2 (12Å, uniform) EP02→12")
    ax1.plot(n_r1, c3_r1, "^-", color=C_NAVY, lw=2.5, ms=8.5, label="R1 (6Å, 全原子) EP02→04")
    for x0, y0, ep in zip(n_r1, c3_r1, ep_r1):
        ax1.annotate(f"R1 EP{ep:02d}", (x0, y0), xytext=(8, -4), textcoords="offset points", fontsize=8.3, fontweight="bold", color=C_NAVY)
    ax1.annotate("R2 EP12\n(+0.149Å)", (n_r2p[-1], c3_r2p[-1]), xytext=(-52, -16), textcoords="offset points", fontsize=8.1, color="#B36B00", fontweight="bold")

    ax1.set_xlabel("验证集平均预测位移模长 ||pred_disp|| (Å)", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax1.set_ylabel("OST C3' RMSD 改善量 (Å, 越高越好)", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax1.set_title("A. 位移步幅 vs 全局 C3' RMSD 收益（单调提升）", fontsize=10.5, fontweight="bold", color=C_NAVY, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    # Panel B: ||pred_disp|| vs OST lDDT & lDDT_no_stereo
    ax2.plot(n_r2p, ld_r2p, "o-", color=C_AMBER, lw=2.0, ms=6.0, label="R2 (12Å) 默认 lDDT")
    ax2.plot(n_r2p, ns_r2p, "o:", color=C_AMBER, lw=1.6, ms=5.0, alpha=0.75, label="R2 (12Å) lDDT_no_stereo")
    ax2.plot(n_r1, ld_r1, "^-", color=C_NAVY, lw=2.6, ms=8.5, label="R1 (6Å) 默认 lDDT")
    ax2.plot(n_r1, ns_r1, "^:", color=C_TEAL, lw=2.2, ms=7.5, label="R1 (6Å) lDDT_no_stereo")
    ax2.scatter([n_r1[0]], [0.6292], marker="*", s=190, color=C_CORAL, zorder=6, label="R1 EP02 + OpenMM (0.6292)")

    ax2.axhline(0.6106, color=C_GRAY, linestyle="--", lw=1.0)
    ax2.axhline(0.6426, color=C_TEAL, linestyle="--", lw=0.9, alpha=0.6)
    ax2.text(0.66, 0.613, "Input lDDT (0.6106)", fontsize=8.0, color=C_GRAY)
    ax2.text(0.62, 0.645, "Input lDDT_no_stereo (0.6426)", fontsize=7.8, color=C_TEAL)
    ax2.annotate("R1 EP02 无松弛\nlDDT=0.6134 (+0.0028)\nns=0.6447 (+0.0021)", xy=(n_r1[0], ld_r1[0]), xytext=(0.45, 0.560),
                 fontsize=8.0, color=C_NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF4FA", edgecolor=C_NAVY, lw=0.8))

    ax2.set_ylim(0.38, 0.665)
    ax2.set_xlabel("验证集平均预测位移模长 ||pred_disp|| (Å)", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax2.set_ylabel("OST 2.8.0 lDDT（越高越好）", fontsize=9.8, fontweight="bold", color=C_NAVY)
    ax2.set_title("B. 步幅-立体化学帕累托权衡：Phase 3 强化护栏动因", fontsize=10.5, fontweight="bold", color=C_NAVY, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.2)
    plt.savefig(OUT_DIR / "Fig3_phase2_pareto_tradeoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_paradigm_matrix()
    fig2_physics_audit_evolution()
    fig3_pareto_tradeoff()
    print("Generated 3 Phase 2 300-DPI figures in", OUT_DIR)
