#!/usr/bin/env python3
"""Generate objective, data-driven Stage A figures directly from reports/phase7_stageA/."""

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

ROOT = Path("reports/phase7_stageA")
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_summaries() -> dict[str, dict]:
    arr = json.loads((ROOT / "stageA_all_summaries.json").read_text(encoding="utf-8"))
    return {d["method"]: d for d in arr}


def load_paired() -> list[dict]:
    with (ROOT / "stageA_paired_stats.tsv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fig1_repro_and_scores(sums: dict[str, dict], repro: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=220)

    # Panel A: Historical vs H200-reproduced test_frozen (67) lDDT & lDDT_no_stereo
    ax = axes[0]
    labels = ["1-step\n(EP 06)", "2-step\n(EP 06)", "Raw +\nOpenMM v1", "1-step +\nOpenMM v1", "Raw +\nOpenMM v2", "1-step +\nOpenMM v2"]
    hist_keys = ["hist_ep06_1step", "hist_ep06_2step", "hist_raw_openmm", "hist_1step_openmm", None, None]
    new_keys = ["repro_ep06_1step", "repro_ep06_2step", "openmm_v1_raw", "openmm_v1_1step", "openmm_v2_raw", "openmm_v2_1step"]

    x = np.arange(len(labels))
    w = 0.34
    h_vals = [sums[k]["lddt_mean"] if k else np.nan for k in hist_keys]
    n_vals = [sums[k]["lddt_mean"] for k in new_keys]
    in_lddt = sums["test_input"]["lddt_mean"]

    bars_h = ax.bar(x[:4] - w / 2, h_vals[:4], w, color="#94A3B8", edgecolor="#334155", linewidth=0.7, label="历史存档（12-18 按 .pt 重评）")
    bars_n = ax.bar(np.r_[x[:4] + w / 2, x[4:]], n_vals, w, color=["#2563EB", "#1D4ED8", "#64748B", "#0EA5E9", "#0D9488", "#0F766E"],
                    edgecolor="#0F172A", linewidth=0.7, label="H200 容器独立重推 / 重跑")
    ax.axhline(in_lddt, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Raw Input 基准 ({in_lddt:.4f})")

    for i, b in enumerate(bars_h):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 - 0.03, v + 0.0007, f"{v:.4f}", ha="center", va="bottom", fontsize=6.8, color="#334155")
    for i, b in enumerate(bars_n):
        v = b.get_height()
        dx = 0.03 if i < 4 else 0.0
        ax.text(b.get_x() + b.get_width() / 2 + dx, v + 0.0007, f"{v:.4f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#0F172A")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.675, 0.713)
    ax.set_ylabel("OST 默认 lDDT（立体化学检查开启，n = 67）", fontsize=9.5)
    ax.set_title("A. test_frozen (67) 历史存档 vs H200 独立复现与 OpenMM v2", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Heavy-atom coordinate diff (H200 BF16 repro vs historical CIFs)
    ax2 = axes[1]
    c_labels = ["val_clean (69)\nEP 06 1-step", "val_clean (69)\nEP 10 1-step", "test_frozen (67)\nEP 06 1-step", "test_frozen (67)\nEP 06 2-step"]
    c_keys = ["val69_ep06_1step_repro_vs_hist", "val69_ep10_1step_repro_vs_hist", "test67_ep06_1step_repro_vs_hist", "test67_ep06_2step_repro_vs_hist"]
    mean_d = [repro[k]["mean_of_mean_diff_a"] for k in c_keys]
    rmsd_d = [repro[k]["mean_rmsd_a"] for k in c_keys]
    x2 = np.arange(len(c_labels))
    b1 = ax2.bar(x2 - 0.18, mean_d, 0.34, color="#3B82F6", label="平均逐原子坐标差 (Å)")
    b2 = ax2.bar(x2 + 0.18, rmsd_d, 0.34, color="#F59E0B", label="平均结构 RMSD 差 (Å)")
    for b in list(b1) + list(b2):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(c_labels, fontsize=8.5)
    ax2.set_ylim(0, 0.027)
    ax2.set_ylabel("跨硬件 BF16 重推坐标差异 (Å)", fontsize=9.5)
    ax2.set_title("B. 锁定权重 H200 独立重推 vs 历史 CIF 坐标一致性", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageA_repro_and_scores.png", dpi=220)
    plt.close(fig)


def fig2_openmm_and_paired(sums: dict[str, dict], paired: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=220)

    # Panel A: Stereochemistry violation targets (NEVER hiding behind 0/0/0 medians!)
    ax = axes[0]
    m_keys = ["test_input", "repro_ep06_2step", "openmm_v1_raw", "openmm_v2_raw", "openmm_v1_1step", "openmm_v2_1step"]
    m_names = ["Raw\nInput", "ABRefine\n2-step", "Raw +\nOMM v1", "Raw +\nOMM v2", "1-step +\nOMM v1", "1-step +\nOMM v2"]
    any_v = [sums[k]["viol_any_targets"] for k in m_keys]
    cl_v = [sums[k]["viol_clashes_nz_targets"] for k in m_keys]
    bd_v = [sums[k]["viol_bad_bonds_nz_targets"] for k in m_keys]
    an_v = [sums[k]["viol_bad_angles_nz_targets"] for k in m_keys]

    x = np.arange(len(m_keys))
    w = 0.2
    ax.bar(x - 1.5 * w, any_v, w, color="#1E293B", label="任一违例（去重靶标数）")
    ax.bar(x - 0.5 * w, cl_v, w, color="#EF4444", label="Clash > 0")
    ax.bar(x + 0.5 * w, bd_v, w, color="#F59E0B", label="Bad Bonds > 0")
    ax.bar(x + 1.5 * w, an_v, w, color="#3B82F6", label="Bad Angles > 0")
    for xi, v in zip(x - 1.5 * w, any_v):
        ax.text(xi, v + 0.8, f"{v}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, fontsize=8.5)
    ax.set_ylim(0, 48)
    ax.set_ylabel("存在违例的靶标数（分母 = 67）", fontsize=9.5)
    ax.set_title("A. 立体化学违例分项统计（同步披露去重总数与三类非零数）", fontsize=10, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Paired ΔlDDT with 95% Bootstrap CI & Holm6 p-value
    ax2 = axes[1]
    want = [
        ("repro_ep06_2step", "input", "all", "2-step vs Raw Input (n=67)"),
        ("openmm_v2_1step", "input", "all", "1-step+OMM v2 vs Raw Input (n=67)"),
        ("repro_ep06_2step", "openmm_v1_raw", "paired_success", "2-step vs OMM v1 (成功64)"),
        ("repro_ep06_2step", "openmm_v2_raw", "all", "2-step vs OMM v2 (全67)"),
        ("openmm_v1_1step", "openmm_v1_raw", "paired_success", "1-step+OMM v1 vs OMM v1 (双成功62)"),
        ("openmm_v2_1step", "openmm_v2_raw", "all", "1-step+OMM v2 vs OMM v2 (全67)"),
        ("openmm_v2_1step", "openmm_v2_raw", "screened64", "1-step+OMM v2 vs OMM v2 (去重64)"),
    ]
    pmap = {(r["method"], r["control"], r["scope"], r["metric"]): r for r in paired}
    y_pos = np.arange(len(want))[::-1]
    for yi, (m, c, sc, lbl) in zip(y_pos, want):
        r = pmap[(m, c, sc, "lddt")]
        imp = float(r["improvement"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        hp = float(r["holm6"])
        sig = hp < 0.05
        col = "#0F766E" if sig else "#64748B"
        ax2.errorbar(imp, yi, xerr=[[imp - lo], [hi - imp]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5)
        tag = f"Δ={imp:+.4f}, Holm p={hp:.2g}" if sig else f"Δ={imp:+.4f}, NS (Holm p={hp:.2g})"
        ax2.text(hi + 0.0008, yi, tag, va="center", ha="left", fontsize=7.8, fontweight="bold" if sig else "normal", color=col)

    ax2.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([w[3] for w in want], fontsize=8.3)
    ax2.set_xlim(-0.005, 0.044)
    ax2.set_xlabel("配对 ΔlDDT 均值及 5,000 次 Bootstrap 95% CI", fontsize=9.5)
    ax2.set_title("B. 严格配对检验（区分 Input 与力场对照、区分全集与成功子集）", fontsize=10, fontweight="bold", pad=8)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageA_openmm_v1_vs_v2.png", dpi=220)
    plt.close(fig)


def fig3_e2e_timing(timings: dict) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=220)

    t1 = timings["test67_ep06_1step"]
    t2 = timings["test67_ep06_2step"]
    om1_r = timings["test67_openmm_v1_raw"]
    om2_r = timings["test67_openmm_v2_raw"]
    om2_h = timings["test67_openmm_v2_1step"]

    methods = [
        "ABRefine 1-step\n(纯神经单步)",
        "ABRefine 2-step\n(纯神经阻尼两步)",
        "1-step + OpenMM v2\n(混合精修，67/67)",
        "Raw + OpenMM v2\n(纯力场修复版，67/67)",
        "Raw + OpenMM v1\n(旧脚本仅成功64条)",
    ]
    prep = [t1["mean_prep_sec_per_rna"], t2["mean_prep_sec_per_rna"], t1["mean_prep_sec_per_rna"], 0.0, 0.0]
    gpu = [t1["mean_gpu_sec_per_rna"], t2["mean_gpu_sec_per_rna"], t1["mean_gpu_sec_per_rna"], 0.0, 0.0]
    write = [t1["mean_write_sec_per_rna"], t2["mean_write_sec_per_rna"], t1["mean_write_sec_per_rna"], 0.0, 0.0]
    omm = [0.0, 0.0, om2_h["mean_e2e_sec_all"], om2_r["mean_e2e_sec_all"], om1_r["mean_e2e_sec_ok"]]

    y = np.arange(len(methods))[::-1]
    h = 0.52
    ax.barh(y, prep, h, color="#93C5FD", label="数据加载与构图准备 (prep)")
    ax.barh(y, gpu, h, left=prep, color="#2563EB", label="神经网络 GPU 前向 (forward)")
    left2 = np.array(prep) + np.array(gpu)
    ax.barh(y, write, h, left=left2, color="#60A5FA", label="CIF 写出 (write)")
    left3 = left2 + np.array(write)
    ax.barh(y, omm, h, left=left3, color="#0D9488", label="OpenMM 完整松弛（含读入/加氢/最小化/写出）")

    totals = left3 + np.array(omm)
    for yi, tot in zip(y, totals):
        ax.text(tot + 0.06, yi, f"{tot:.3f} s/RNA", va="center", ha="left", fontsize=9, fontweight="bold", color="#0F172A")

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9)
    ax.set_xlim(0, 3.65)
    ax.set_xlabel("单卡 H200 统一端到端墙钟耗时均值（秒 / RNA，test_frozen n = 67）", fontsize=9.5)
    ax.set_title("同平台统一口径端到端耗时拆解（含 I/O、预处理、计算与写出，排除旧口径 0 秒失败项）", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(FIGS / "fig_stageA_e2e_timing.png", dpi=220)
    plt.close(fig)


def main() -> None:
    sums = load_summaries()
    repro = json.loads((ROOT / "stageA_coord_repro.json").read_text(encoding="utf-8"))
    timings = json.loads((ROOT / "stageA_timings.json").read_text(encoding="utf-8"))
    paired = load_paired()
    fig1_repro_and_scores(sums, repro)
    fig2_openmm_and_paired(sums, paired)
    fig3_e2e_timing(timings)
    print("Generated 3 Stage A figures in", FIGS)


if __name__ == "__main__":
    main()
