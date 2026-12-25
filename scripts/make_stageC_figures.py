#!/usr/bin/env python3
"""Generate objective, data-driven Stage C figures directly from reports/phase7_stageC/."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path("reports/phase7_stageC")
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_summary() -> dict[str, dict]:
    out = {}
    with (ROOT / "stageC_val69_summary.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["method"]] = r
    return out


def load_paired() -> dict[tuple[str, str, str], dict]:
    out = {}
    with (ROOT / "stageC_val69_paired.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[(r["method"], r["control"], r["metric"])] = r
    return out


def fig1_ablation_and_mechanism(S: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7), dpi=220)

    # Panel A: Pure neural vs Hybrid (+OpenMM v2) lDDT across ablation ladder
    ax = axes[0]
    ccd_2s = [float(S[f"ccd_s{sd}_ep06_2step"]["lddt_mean"]) for sd in (42, 137, 2026)]
    ccd_2s_omm = [float(S[f"ccd_s{sd}_ep06_2step_omm"]["lddt_mean"]) for sd in (42, 137, 2026)]

    labels = [
        "OpenMM v2\n(纯力场)",
        "历史 v1\n(EP 06)",
        "N4: CCD\n(3-seed)",
        "N5: 双尺度\n(软护栏)",
        "N6: 碱基先验\n(软护栏)",
        "N8: OT-CFM\n(Euler-4)",
        "v2: N5+N6\n+紧护栏",
    ]
    pure_vals = [
        np.nan,
        float(S["hist_ep06_2step"]["lddt_mean"]),
        float(np.mean(ccd_2s)),
        float(S["n5_hier_ep04_2step"]["lddt_mean"]),
        float(S["n6_bi_ep04_1step"]["lddt_mean"]),
        float(S["n8_otcfm_ep04_nfe4"]["lddt_mean"]),
        float(S["n5n6_trb_ep10_2step"]["lddt_mean"]),
    ]
    hyb_vals = [
        float(S["val_openmm_v2_raw"]["lddt_mean"]),
        float(S["hist_ep06_2step_omm"]["lddt_mean"]),
        float(np.mean(ccd_2s_omm)),
        float(S["n5_hier_ep04_1step_omm"]["lddt_mean"]),
        float(S["n6_bi_ep04_1step_omm"]["lddt_mean"]),
        float(S["n8_otcfm_ep04_nfe4_omm"]["lddt_mean"]),
        float(S["n5n6_trb_ep10_2step_omm"]["lddt_mean"]),
    ]
    pure_err = [0, 0, float(np.std(ccd_2s)), 0, 0, 0, 0]
    hyb_err = [0, 0, float(np.std(ccd_2s_omm)), 0, 0, 0, 0]

    x = np.arange(len(labels))
    w = 0.36
    in_lddt = float(S["val_input"]["lddt_mean"])
    ax.axhline(in_lddt, color="#DC2626", linestyle="--", linewidth=1.1, label=f"Raw Input ({in_lddt:.4f})")

    b1 = ax.bar(x[1:] - w / 2, pure_vals[1:], w, yerr=pure_err[1:], capsize=3, color="#2563EB", edgecolor="#0F172A", linewidth=0.7, label="纯神经最优（零力场）")
    b2 = ax.bar(np.r_[x[0], x[1:] + w / 2], hyb_vals, w, yerr=hyb_err, capsize=3, color=["#64748B"] + ["#0F766E"] * 6, edgecolor="#0F172A", linewidth=0.7, label="混合（+ OpenMM v2）")

    for b, v in zip(b1, pure_vals[1:]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    for b, v in zip(b2, hyb_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0006, f"{v:.4f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0F172A", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0.610, 0.653)
    ax.set_ylabel("val_clean (n = 69) OST 默认 lDDT ↑", fontsize=9.0)
    ax.set_title("A. Stage C 全量方法消融阶梯（纯神经 vs 混合）", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Mechanism scatter — Violation count vs lDDT_no_stereo
    ax2 = axes[1]
    pts = [
        ("val_input", "Raw Input", "#94A3B8", (8, -6)),
        ("val_openmm_v2_raw", "OpenMM v2", "#64748B", (-68, -6)),
        ("hist_ep06_2step", "历史 v1 2-step", "#60A5FA", (8, 5)),
        ("ccd_s42_ep06_2step", "CCD 2-step", "#2563EB", (-2, -26)),
        ("n5_hier_ep08_1step", "N5 软护栏 (EP08)", "#F59E0B", (-82, -24)),
        ("n6_bi_ep06_1step", "N6 软护栏 (EP06)", "#E11D48", (-45, -28)),
        ("n8_otcfm_ep10_nfe4", "N8 OT-CFM (EP10)", "#A855F7", (10, -4)),
        ("n5n6_trb_ep10_2step", "v2 纯神经 2-step", "#0EA5E9", (-18, 14)),
        ("n5n6_trb_ep10_2step_omm", "v2 2-step+OMM", "#0F766E", (-18, -28)),
    ]
    in_aa = float(S["val_input"]["all_atom_rmsd_mean"])
    for key, lbl, col, (dx, dy) in pts:
        r = S[key]
        xv = float(r["viol_any_targets"])
        yv = float(r["lddt_no_stereo_mean"])
        daa = in_aa - float(r["all_atom_rmsd_mean"])
        sz = 65 + max(0.0, daa) * 1600
        ax2.scatter(xv, yv, s=sz, color=col, edgecolor="#0F172A", linewidth=1.0, zorder=4)
        ax2.annotate(f"{lbl}\n(ΔAA={daa:+.3f}Å)", xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.2, fontweight="bold" if "v2" in lbl else "normal", color="#0F172A")

    # Arrow showing tight-RB diagnosis fix from N5/N6 soft -> v2 tight
    ax2.annotate("", xy=(25.0, 0.6456), xytext=(54.5, 0.6468),
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.6, ls="--"))
    ax2.text(39.0, 0.64755, "收紧刚体护栏 + 温和先验：违例腰斩且保住高几何精度", ha="center", va="bottom", fontsize=7.5, color="#0F766E", fontweight="bold")

    ax2.set_xlim(15, 67)
    ax2.set_ylim(0.6392, 0.6484)
    ax2.set_xlabel("存在立体化学违例的靶标数（分母 = 69，越左越洁净）", fontsize=9.0)
    ax2.set_ylabel("非立体化学真实几何精度 lDDT_no_stereo ↑", fontsize=9.0)
    ax2.set_title("B. 机理诊断图：几何推进（点大小=ΔAA RMSD）与违例抑制的权衡突破", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageC_ablation_overview.png", dpi=220)
    plt.close(fig)


def fig2_3seed_and_otcfm(S: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)

    # Panel A: 3-Seed CCD stability across 4 inference regimes
    ax = axes[0]
    regimes = [("1step", "纯神经 1-step"), ("2step", "纯神经 2-step"), ("1step_omm", "1-step + OMM v2"), ("2step_omm", "2-step + OMM v2")]
    seeds = [("42", "#2563EB"), ("137", "#0EA5E9"), ("2026", "#0F766E")]
    x = np.arange(len(regimes))
    w = 0.21
    for si, (sd, col) in enumerate(seeds):
        vals = [float(S[f"ccd_s{sd}_ep06_{rg}"]["lddt_mean"]) for rg, _ in regimes]
        ax.bar(x + (si - 1) * w, vals, w, color=col, edgecolor="#0F172A", linewidth=0.6, label=f"CCD seed={sd}")

    # Overlay historical v1 and final v2 markers
    hist_v = [float(S[f"hist_ep06_{rg}"]["lddt_mean"]) for rg, _ in regimes]
    v2_v = [float(S[f"n5n6_trb_ep10_{rg}"]["lddt_mean"]) for rg, _ in regimes]
    ax.plot(x, hist_v, "s--", color="#64748B", markersize=6.5, linewidth=1.3, label="历史经验模板 v1 (EP06)")
    ax.plot(x, v2_v, "D-", color="#E11D48", markersize=7.0, linewidth=1.6, label="锁定升级版 v2 (N5+N6+紧护栏)")

    for xi, (rg, _) in enumerate(regimes):
        arr = [float(S[f"ccd_s{sd}_ep06_{rg}"]["lddt_mean"]) for sd, _ in seeds]
        ax.text(xi, max(arr + [v2_v[xi]]) + 0.0007, f"3-seed\n{np.mean(arr):.4f}±{np.std(arr):.4f}", ha="center", va="bottom", fontsize=7.0, color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes], fontsize=8.4)
    ax.set_ylim(0.625, 0.644)
    ax.set_ylabel("val_clean (n = 69) OST 默认 lDDT ↑", fontsize=9.0)
    ax.set_title("A. N4 PDB CCD 三随机种子复现稳定性与 v2 跨越提升", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=7.4, ncol=2, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: N8 OT-CFM NFE scaling vs direct regression 2-step
    ax2 = axes[1]
    nfes = [1, 2, 4, 8]
    ot_lddt = [float(S[f"n8_otcfm_ep04_nfe{n}"]["lddt_mean"]) for n in nfes]
    ot_viol = [int(S[f"n8_otcfm_ep04_nfe{n}"]["viol_any_targets"]) for n in nfes]

    l1 = ax2.plot(nfes, ot_lddt, "o-", color="#7C3AED", linewidth=2.2, markersize=7, label="N8 OT-CFM Euler lDDT (左轴)")
    ax2.axhline(float(S["ccd_s42_ep06_2step"]["lddt_mean"]), color="#2563EB", linestyle="--", linewidth=1.2, label="CCD 2-step lDDT (0.6343)")
    ax2.axhline(float(S["n5n6_trb_ep10_2step"]["lddt_mean"]), color="#0F766E", linestyle="-.", linewidth=1.4, label="v2 纯神经 2-step lDDT (0.6386)")
    for n, lv in zip(nfes, ot_lddt):
        ax2.text(n, lv + 0.0005, f"{lv:.4f}", ha="center", va="bottom", fontsize=7.8, color="#5B21B6", fontweight="bold")
    ax2.set_xticks(nfes)
    ax2.set_xticklabels(["NFE=1\n(0.15s)", "NFE=2\n(0.23s)", "NFE=4\n(0.39s)", "NFE=8\n(0.69s)"], fontsize=8.3)
    ax2.set_ylim(0.622, 0.641)
    ax2.set_ylabel("OST 默认 lDDT ↑", fontsize=9.0, color="#5B21B6")
    ax2.set_xlabel("OT-CFM ODE 采样步数（注：Heun-4 因 t=1.0>0.98 越界崩溃至 0.5296）", fontsize=8.3)

    ax2r = ax2.twinx()
    l2 = ax2r.bar(np.array(nfes) + 0.22, ot_viol, width=0.35, color="#F59E0B", alpha=0.38, edgecolor="#B45309", label="OT-CFM 违例靶标数 (右轴)")
    for n, vv in zip(nfes, ot_viol):
        ax2r.text(n + 0.22, vv + 0.8, f"{vv}/69", ha="center", va="bottom", fontsize=7.4, color="#92400E")
    ax2r.set_ylim(0, 48)
    ax2r.set_ylabel("立体化学违例靶标数 ↓", fontsize=9.0, color="#B45309")

    lines = l1 + ax2.lines[1:]
    labels_all = [l.get_label() for l in lines] + ["OT-CFM 违例靶标数 (右轴)"]
    ax2.legend(lines + [l2], labels_all, loc="upper right", fontsize=7.2, frameon=True)
    ax2.set_title("B. N8 OT-CFM NFE 步数扩展规律 vs 阻尼两步直接回归", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageC_3seed_and_otcfm.png", dpi=220)
    plt.close(fig)


def fig3_paired_forest(P: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=220)

    specs_lddt = [
        ("n5n6_trb_ep10_2step", "val_input", "v2 纯神经 2-step vs Raw Input"),
        ("n5n6_trb_ep10_2step", "val_openmm_v2_raw", "v2 纯神经 2-step vs OpenMM v2"),
        ("n5n6_trb_ep10_2step", "hist_ep06_2step", "v2 纯神经 2-step vs 历史 v1 2-step"),
        ("n5n6_trb_ep10_2step", "hist_ep06_1step_omm", "v2 纯神经 2-step vs 历史 v1+OMM"),
        ("n5n6_trb_ep10_2step_omm", "val_input", "v2 2-step+OMM vs Raw Input"),
        ("n5n6_trb_ep10_2step_omm", "val_openmm_v2_raw", "v2 2-step+OMM vs OpenMM v2"),
        ("n5n6_trb_ep10_2step_omm", "hist_ep06_1step_omm", "v2 2-step+OMM vs 历史 v1+OMM"),
    ]
    _plot_forest(axes[0], P, specs_lddt, "lddt", "A. 锁定模型 v2 精确配对 ΔlDDT（val_clean, n = 69）", (-0.002, 0.048))
    _plot_forest(axes[1], P, specs_lddt, "all_atom_rmsd", "B. 锁定模型 v2 精确配对 Δ全原子 RMSD（Å，>0 为降低）", (-0.004, 0.098))

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageC_paired_forest.png", dpi=220)
    plt.close(fig)


def _plot_forest(ax, P, specs, metric, title, xlim):
    y = np.arange(len(specs))[::-1]
    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.1)
    for yi, (m, c, lbl) in zip(y, specs):
        r = P[(m, c, metric)]
        imp = float(r["improvement"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        pv = float(r["p"])
        hp = float(r["holm"])
        if hp < 0.05:
            col, sig = "#0F766E", f"Holm p={hp:.2g}"
        elif pv < 0.05:
            col, sig = "#2563EB", f"p={pv:.2g} (Holm NS)"
        else:
            col, sig = "#64748B", f"NS p={pv:.2g}"
        ax.errorbar(imp, yi, xerr=[[imp - lo], [hi - imp]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=6.2)
        ax.text(hi + (xlim[1] - xlim[0]) * 0.018, yi, f"{imp:+.4f}, {sig}", va="center", ha="left", fontsize=7.6, fontweight="bold" if hp < 0.05 else "normal", color=col)
    ax.set_yticks(y)
    ax.set_yticklabels([x[2] for x in specs], fontsize=8.1)
    ax.set_xlim(*xlim)
    ax.set_xlabel("配对均值改善及 5,000 次 Bootstrap 95% CI", fontsize=8.8)
    ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main() -> None:
    S = load_summary()
    P = load_paired()
    fig1_ablation_and_mechanism(S)
    fig2_3seed_and_otcfm(S)
    fig3_paired_forest(P)
    print("Generated 3 Stage C figures in", FIGS)


if __name__ == "__main__":
    main()
