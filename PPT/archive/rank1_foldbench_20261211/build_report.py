"""Build the paired FoldBench figures and six-slide PowerPoint from a downloaded evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[1] / "Code_Flow_matching" / "evaluation"
DEFAULT_RUN = "rank1_foldbench_v3e49_abe06_20261210_155348"
MODELS = ("v3_epoch49", "abrefine_epoch06")
METRICS = ("lddt", "tm_score", "gdt_ts", "c3_rmsd_a")
LABEL = dict(lddt="lDDT ↑", tm_score="TM-score ↑", gdt_ts="GDT-TS ↑", c3_rmsd_a="C3′ RMSD (Å) ↓",
             input="Protenix 输入", v3_epoch49="V3 e49", abrefine_epoch06="ABRefine e06", native="实验结构")
COLOR = dict(input="#637691", v3_epoch49="#21749b", abrefine_epoch06="#ba532d", native="#1b7c68",
             ink="#182c40", muted="#52667b", grid="#dce5ed", bg="#f4f7fa")
STEREO = {"model_clashes": "碰撞记录", "model_bad_bonds": "键长异常记录", "model_bad_angles": "键角异常记录"}


def setup_font():
    fonts = [Path("/System/Library/Fonts/STHeiti Medium.ttc"), Path("/System/Library/Fonts/PingFang.ttc")]
    for path in fonts:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = [font_manager.FontProperties(fname=path).get_name(), "DejaVu Sans"]
            break
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams.update({
        "font.size": 11, "axes.labelcolor": COLOR["ink"], "text.color": COLOR["ink"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": COLOR["grid"],
        "xtick.color": COLOR["muted"], "ytick.color": COLOR["muted"],
        "axes.unicode_minus": False, "svg.fonttype": "path",
    })


def load(run, archive):
    pair = pd.read_csv(run / "paired_metrics.tsv", sep="\t")
    summary = pd.read_csv(run / "summary.tsv", sep="\t")
    viewer = json.loads((run / "viewer_manifest.json").read_text())
    if viewer["openstructure_version"] != "OpenStructure 2.8.0":
        raise ValueError("Report text and diagnostics expect OpenStructure 2.8.0")
    keys = ["split", "pdb_id", "model"]
    if pair.duplicated(keys).any():
        raise ValueError("Duplicate paired results")
    counter = Counter(target["split"] for target in viewer["targets"])
    if counter != {"val": 103, "test": 67}:
        raise ValueError(f"Unexpected targets in this report {counter}")
    rows = []
    for (split, model), group in pair.groupby(["split", "model"], sort=False):
        if len(group) != counter[split]:
            raise ValueError(f"Unpaired targets in {split}, {model}")
        for field in METRICS:
            before, after = (group[f"{role}_{field}"].to_numpy() for role in ("before", "after"))
            gain = (after - before) * (-1 if field == "c3_rmsd_a" else 1)
            expected = summary.query("split == @split and model == @model and metric == @field").iloc[0]
            np.testing.assert_allclose([before.mean(), after.mean(), gain.mean(), np.median(gain)],
                                       [expected.before_mean, expected.after_mean, expected.mean_improvement, expected.median_improvement])
            np.testing.assert_allclose(gain, group[f"improvement_{field}"], atol=1e-12)
            sampled = np.random.default_rng(4612).choice(gain, (20000, gain.size), replace=True).mean(axis=1)
            rows.append(dict(split=split, model=model, metric=field, n=len(gain),
                             pre=before.mean(), post=after.mean(), mean=gain.mean(), median=np.median(gain),
                             low=np.quantile(sampled, .025), high=np.quantile(sampled, .975),
                             better=int((gain > 1e-9).sum()), tie=int((abs(gain) <= 1e-9).sum()),
                             worse=int((gain < -1e-9).sum())))
    for (split, model), group in pair[pair.model.isin(MODELS)].groupby(["split", "model"]):
        for _, row in group.iterrows():
            target = next(t for t in viewer["targets"] if (t["split"], t["pdb_id"]) == (split, row.pdb_id))
            if (target["seed"], target["sample"]) != (row.seed, row["sample"]):
                raise ValueError(f"Candidate mismatch {split}/{row.pdb_id}")
            for metric in METRICS:
                np.testing.assert_allclose(
                    [row[f"before_{metric}"], row[f"after_{metric}"]],
                    [target["scores"]["input"]["metrics"][metric], target["scores"][model]["metrics"][metric]])
    raw = []
    with tarfile.open(archive, "r|gz") as handle:
        for member in handle:
            parts = Path(member.name).parts
            if (not member.isfile() or len(parts) != 6 or parts[1] != "ost"
                    or parts[-1] not in ("standard.json", "lddt.json")):
                continue
            _, _, split, pdb, role, protocol = parts
            data = json.load(handle.extractfile(member))
            if data.get("status") != "SUCCESS" or "lddt" not in data or any(k not in data for k in STEREO):
                continue
            raw.append(dict(split=split, pdb_id=pdb, role=role, protocol=protocol,
                            checked=not data["lddt_no_stereochecks"], lddt=data["lddt"],
                            mapping=json.dumps(data.get("chain_mapping"), sort_keys=True),
                            **{key: len(data[key]) for key in STEREO}))
    raw = pd.DataFrame(raw).sort_values("protocol", ascending=False).drop_duplicates(["split", "pdb_id", "role"])
    for target in viewer["targets"]:
        for role in ("input", *MODELS):
            item = raw.query("split == @target['split'] and pdb_id == @target['pdb_id'] and role == @role")
            if len(item) != 1 or not item.iloc[0].checked:
                raise ValueError(f"Missing stereo audit {target['pdb_id']} {role}")
            np.testing.assert_allclose(item.iloc[0].lddt, target["scores"][role]["metrics"]["lddt"])
    return pair, pd.DataFrame(rows), raw, viewer


def save(fig, folder, name):
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{name}.{ext}", dpi=260, facecolor="white", bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def legend(ax, names):
    return ax.legend([plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=COLOR[key]) for key in names],
                     [LABEL[key] for key in names], frameon=False, ncol=len(names), loc="upper center")


def overall_plot(stats, folder):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), layout="constrained")
    for ax, metric in zip(axes.ravel(), METRICS):
        subset = stats[stats.metric == metric].set_index(["split", "model"])
        vals = []
        for split, y in (("test", 1), ("val", 0)):
            v3 = subset.loc[(split, MODELS[0])]
            ab = subset.loc[(split, MODELS[1])]
            for name, value, offset in (("input", v3.pre, .23), (MODELS[0], v3.post, 0), (MODELS[1], ab.post, -.23)):
                vals.append(value); ax.scatter(value, y + offset, s=32, color=COLOR[name], zorder=3)
                ax.annotate(f"{value:.3f}", (value, y+offset), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=9, color=COLOR[name])
        ax.set_xlim(0 if metric != "c3_rmsd_a" else min(vals)*.78,
                    1.02 if metric != "c3_rmsd_a" else max(vals)*1.16)
        ax.set_yticks([0,1], ["验证  103", "测试  67"])
        ax.set_ylim(-.46,1.48)
        ax.set_title(LABEL[metric], loc="left", fontsize=14, weight="bold")
        ax.grid(axis="x", color=COLOR["grid"], alpha=.85)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.legend([plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=COLOR[key]) for key in ("input", *MODELS)],
               [LABEL[key] for key in ("input", *MODELS)], loc="outside upper center", frameon=False, ncol=3)
    save(fig, folder, "01_四指标配对均值")


def difference_plot(stats, pair, folder):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.7), layout="constrained")
    rng = np.random.default_rng(783)
    for ax, metric in zip(axes.ravel(), METRICS):
        sub = pair[(pair.split == "test") & pair.model.isin(MODELS)]
        for i, model in enumerate(MODELS[::-1]):
            values = sub[sub.model == model][f"improvement_{metric}"].to_numpy()
            row = stats.query("split == 'test' and model == @model and metric == @metric").iloc[0]
            ax.scatter(values, i + rng.uniform(-.17,.17, values.size), s=12, alpha=.38, color=COLOR[model], linewidths=0)
            ax.errorbar(row["mean"], i+.28, xerr=[[row["mean"]-row.low],[row.high-row["mean"]]],
                        marker="D", markersize=5, capsize=3, linewidth=2, color=COLOR[model], zorder=5)
        ax.set_ylim(-.35,1.55); ax.axvline(0,color="#7389a0",linewidth=1,linestyle="--",zorder=0)
        ax.set_yticks([0,1],[LABEL[key] for key in MODELS[::-1]])
        ax.set_title(LABEL[metric], loc="left", fontsize=14, weight="bold")
        ax.set_xlabel("配对改善量")
        ax.grid(axis="x", color=COLOR["grid"], alpha=.7)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    save(fig, folder, "02_测试集逐样本改善与置信区间")


def stereo_plot(raw, folder):
    test = raw[raw.split == "test"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.35), layout="constrained")
    rng = np.random.default_rng(912)
    roles = ("input", *MODELS)
    for ax, (field, label) in zip(axes, STEREO.items()):
        boxes = ax.boxplot([test[test.role == role][field] for role in roles], positions=[0,1,2], widths=.43,
                           patch_artist=True, showfliers=False, medianprops={"color": COLOR["ink"], "linewidth": 1.8},
                           whiskerprops={"color": "#697e91"}, capprops={"color": "#697e91"})
        for i, (role, box) in enumerate(zip(roles, boxes["boxes"])):
            box.set(facecolor=COLOR[role], alpha=.14, edgecolor=COLOR[role])
            values = test[test.role == role][field]
            ax.scatter(i+rng.uniform(-.16,.16,len(values)), values, s=8, alpha=.4, color=COLOR[role], linewidths=0)
            ax.text(i,1.005, f"{values.median():.0f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=COLOR[role], fontsize=9)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xticks(range(3), ["输入", "V3", "ABRefine"])
        ax.set_title(label, fontsize=12, pad=22)
        ax.grid(axis="y", color=COLOR["grid"], alpha=.75)
    axes[0].set_ylabel("每个结构的记录数")
    save(fig, folder, "03_测试集OST立体化学记录")


def c3_coordinates(path, chain):
    block = gemmi.cif.read_file(str(path)).sole_block()
    table = block.find("_atom_site.", ["label_asym_id","label_seq_id","label_atom_id","Cartn_x","Cartn_y","Cartn_z","pdbx_PDB_model_num"])
    coords = {}
    first_model = gemmi.cif.as_string(table[0][6])
    for row in table:
        label = gemmi.cif.as_string(row[1])
        if (gemmi.cif.as_string(row[0]) == chain and gemmi.cif.as_string(row[2]) in ("C3'", "C3*")
                and gemmi.cif.as_string(row[6]) == first_model):
            coords.setdefault(label, [float(row[i]) for i in (3,4,5)])
    return coords


def case_plot(run, target, folder):
    paths = target["structures"]
    roles = ("input", *MODELS)
    reference = c3_coordinates(run / paths["native_aligned"], target["native_label_chain_id"])
    other = {role: c3_coordinates(run / paths[role], target["predicted_chain_id"]) for role in roles}
    mapped = target["residue_mapping"]
    native = np.array([reference.get(str(row["native_label_seq_id"]), [np.nan]*3) for row in mapped])
    use = np.isfinite(native).all(axis=1)
    center = native[use].mean(axis=0)
    _, _, basis = np.linalg.svd(native[use]-center)
    project = lambda points: (points-center) @ basis[:2].T
    native = project(native)
    coords = {role: project(np.array([values.get(str(row["predicted_label_seq_id"]), [np.nan]*3) for row in mapped]))
              for role, values in other.items()}
    all_xy = np.concatenate([native, *coords.values()])
    finite = all_xy[np.isfinite(all_xy).all(axis=1)]
    xlim, ylim = [(p.min()-2,p.max()+2) for p in finite.T]
    fig, axes = plt.subplots(1,3,figsize=(11,3.3),layout="constrained")
    for ax, role in zip(axes, roles):
        ax.plot(*native.T, color=COLOR["native"], alpha=.63, lw=1.9, label="实验结构")
        ax.plot(*coords[role].T,color=COLOR[role],alpha=.97,lw=1.9,label=LABEL[role])
        ax.set(xlim=xlim,ylim=ylim,aspect="equal",xticks=[],yticks=[])
        ax.spines[["left","bottom"]].set_visible(False)
        ax.set_title(LABEL[role],fontsize=13)
        ax.legend(frameon=False,fontsize=9,loc="lower center",bbox_to_anchor=(.5,-.09),ncol=2)
    save(fig, folder, "04_7WII的C3轨迹叠合")


def add_text(slide, text, x, y, w, h, size=18, color="182C40", bold=False):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    for i,line in enumerate(text.split("\n")):
        paragraph = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        paragraph.text = line
        paragraph.font.name = "PingFang SC"
        paragraph.font.size = Pt(size); paragraph.font.bold = bold
        paragraph.font.color.rgb = RGBColor.from_string(color)
        paragraph.space_after = Pt(6)
    return tf


def add_box(slide, x, y, w, h, fill="F1F5F8", line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        shape.line.color.rgb = RGBColor.from_string(line)
    else:
        shape.line.fill.background()
    shape.adjustments[0] = .08
    return shape


def add_figure(slide, path, x, y, zone_w, zone_h):
    from PIL import Image

    with Image.open(path) as image:
        ratio = image.width / image.height
    w = min(zone_w, zone_h * ratio)
    h = w / ratio
    slide.shapes.add_picture(str(path), Inches(x+(zone_w-w)/2), Inches(y+(zone_h-h)/2), Inches(w), Inches(h))


def add_slide(pres, title, subtitle, source):
    slide = pres.slides.add_slide(pres.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
    add_text(slide, title, .56,.33,12.15,.71,29,bold=True)
    add_text(slide, subtitle, .58,1.08,12.1,.38,13,color="52667B")
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.57), Inches(1.51), Inches(12.18), Inches(.015))
    rule.fill.solid(); rule.fill.fore_color.rgb = RGBColor.from_string("DCE5ED"); rule.line.fill.background()
    add_text(slide, source, .58,7.10,11.6,.23,9,color="52667B")
    add_text(slide, f"{len(pres.slides):02d}", 12.15,7.01,.58,.32,12,color="52667B")
    return slide


def add_case_table(slide, target, x=.85, y=5.35):
    headers = ["结构", "lDDT", "TM-score", "GDT-TS", "C3′ RMSD (Å)"]
    values = [[LABEL[role], *(f"{target['scores'][role]['metrics'][metric]:.3f}" for metric in METRICS)]
              for role in ("input", *MODELS)]
    table = slide.shapes.add_table(4,5,Inches(x), Inches(y), Inches(11.6), Inches(1.26)).table
    for i,row in enumerate([headers, *values]):
        for j,text in enumerate(row):
            cell = table.cell(i,j)
            cell.text = text
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor.from_string("E7EFF5" if i == 0 else "F6F8FA")
            p = cell.text_frame.paragraphs[0]; p.font.name = "PingFang SC"; p.font.size = Pt(13); p.font.bold = i == 0
            p.font.color.rgb = RGBColor.from_string("182C40")


def deck(folder, figures, raw, target):
    pres = Presentation(); pres.slide_width = Inches(13.333); pres.slide_height = Inches(7.5)
    source = "Data_PT_V2 冻结 rank-1 · OpenStructure 2.8.0 · 验证 103 / 测试 67"
    slide = add_slide(pres, "RNA 精修在四项结构指标上是否一致改善？", "对同一个 Protenix 候选比较输入、V3 e49 和 ABRefine e06", source)
    for x, head, body in [
        (.64,"固定评估样本","验证 103 个 PDB\n测试 67 个 PDB\n每个 PDB 使用冻结 rank-1"),
        (4.70,"各自的推理实现","V3 e49 · 重构前 TorchMD\nABRefine e06 · 当前实现\n统一 FP32 一步残差推理"),
        (8.76,"配对与评分","两套精修都对应同一输入\n以同一实验 CIF 为参照\n完整评分 510 份结构"),
    ]:
        add_box(slide,x,1.95,3.91,2.32)
        add_text(slide,head,x+.19,2.18,3.5,.42,18,bold=True)
        add_text(slide,body,x+.19,2.78,3.5,1.25,15)
    add_text(slide,"lDDT 评估局部距离 · TM-score 与 GDT-TS 评估整体一致性 · C3′ RMSD 评估骨架偏差",
             .73,4.82,11.94,.38,16,color="52667B")
    add_text(slide,"每个目标等权，验证集与测试集分别报告。",.73,5.58,11.8,.54,20,bold=True)
    slide.notes_slide.notes_text_frame.text = (
        "先讲评估问题。过去主要看 Kabsch 对齐后的可观测原子 RMSD。"
        "这次保留同一个 Protenix ranking_score 最高的可用候选，对同一实验 CIF 分别评估输入、V3 e49 和 ABRefine e06。"
        "验证集 103 个、测试集 67 个，三个结构版本均完整打分。"
        "C3′ RMSD 的原子范围取对应的 C3′，与此前全原子口径分别解释。"
    )
    slide = add_slide(pres,"两套精修均降低 C3′ RMSD，另外三项均值下降",
                      "评估集各自汇总。点为同一批目标的均值。",source)
    add_figure(slide, figures / "01_四指标配对均值.png",.54,1.67,12.23,4.96)
    add_text(slide,"测试集 lDDT 由 0.666 降至 V3 的 0.256 和 ABRefine 的 0.022。",.75,6.63,11.84,.32,15,bold=True)
    slide.notes_slide.notes_text_frame.text = (
        "先讲测试集，再核对验证集趋势。测试集平均 C3′ RMSD 由 11.295 Å 降至 V3 的 11.245 Å 和 ABRefine 的 11.099 Å。"
        "同时测试集 lDDT、TM-score、GDT-TS 均值都下降，ABRefine 的下降更大。验证集也呈现三项下降和 C3′ RMSD 下降。"
        "验证集 ABRefine 的 TM-score 为 0.480，V3 为 0.473，两者均低于输入的 0.500。"
    )
    slide = add_slide(pres,"测试集的 C3′ RMSD 改善幅度有限",
                      "散点表示 67 个配对目标，菱形和横线表示均值及逐 PDB bootstrap 95% 区间。",source)
    add_figure(slide, figures / "02_测试集逐样本改善与置信区间.png",.53,1.65,12.26,4.95)
    add_text(slide,"C3′ RMSD 平均改善的 95% 区间均跨 0。中位改善为 V3 0.000 Å、ABRefine 0.054 Å。",
             .73,6.61,12.0,.38,14,bold=True)
    slide.notes_slide.notes_text_frame.text = (
        "每个点是同一 PDB 精修前后的变化，统一为正数代表改善。每项以 PDB 为单位配对重采样 20,000 次。"
        "C3′ RMSD 的测试集平均改善为 V3 0.050 Å（95% 区间 −0.036 到 +0.138）和 ABRefine 0.196 Å"
        "（−0.006 到 +0.412）。两者的区间跨 0。ABRefine 对 V3 的差值也是如此（+0.146 Å，−0.025 到 +0.330）。"
        "V3 有 33/67 个目标 C3′ RMSD 改善，ABRefine 有 39/67 个。两模型各有 0 个测试目标的 lDDT 改善。"
        "逐 PDB 区间描述该样本集合的波动，同源关系会影响独立性。"
    )
    slide = add_slide(pres,"lDDT 回退伴随大量立体化学异常",
                      "主结果使用 OpenStructure 的默认立体化学检查。",source)
    add_figure(slide, figures / "03_测试集OST立体化学记录.png",.55,1.86,12.23,3.81)
    med = raw[raw.split == "test"].groupby("role").median(numeric_only=True)
    add_text(slide,f"测试集键长异常记录中位数 · 输入 {med.loc['input','model_bad_bonds']:.0f}，V3 {med.loc[MODELS[0],'model_bad_bonds']:.0f}，ABRefine {med.loc[MODELS[1],'model_bad_bonds']:.0f}。",
             .75,5.86,11.8,.35,16,bold=True)
    add_text(slide,"异常计数支持局部几何退化。关闭立体化学检查的 lDDT 复评可量化该检查对下降幅度的贡献。",
             .75,6.37,11.8,.42,14,color="52667B")
    slide.notes_slide.notes_text_frame.text = (
        "这里展示 OpenStructure 原始评分 JSON 中的记录数，纵轴用对称对数刻度保留零值。"
        "测试集的碰撞记录中位数为输入 2、V3 140、ABRefine 258。键长异常为 0、250、496，键角异常为 0、144、212。"
        "测试集 lDDT 恰为 0 的目标数是 0、16、31。三种结构的 OpenStructure 链映射在 170 个目标中逐个一致。"
        "默认评分包含立体化学检查。把它关掉重算 lDDT 可进一步辨别几何异常剔除与局部距离变化各占多少。"
        "OpenStructure 2.8 命令说明 https://openstructure.org/docs/2.8/actions/ 。"
    )
    slide = add_slide(pres,"7WII 展示骨架更近与局部质量回退可以并存",
                      "测试集示例 · 50 nt · 三图使用同一叠合坐标系和二维投影",source)
    add_figure(slide, figures / "04_7WII的C3轨迹叠合.png",.64,1.71,12.05,3.38)
    add_case_table(slide,target)
    slide.notes_slide.notes_text_frame.text = (
        "7WII 是事后挑选用于解释指标分歧的测试例子，来自同一 seed 329、sample 0。"
        "细看 ABRefine 后，C3′ RMSD 3.853 到 2.478 Å，TM-score 0.439 到 0.498，GDT-TS 0.679 到 0.714，"
        "同时 lDDT 0.777 到 0.012。图用数据包内已叠合的实验坐标，三个面板共享同一个投影和比例。"
        "可用网页切换三层和局部残基，图区用于展示形状关系。"
    )
    slide = add_slide(pres,"结论与下一轮验证", "测试集表现用于判断泛化，验证集用于下一轮选模。",source)
    groups = [
        ("V3 e49", "测试集 C3′ RMSD 平均改善 0.050 Å。lDDT、TM-score 与 GDT-TS 回退幅度小于 ABRefine。"),
        ("ABRefine e06", "测试集 C3′ RMSD 平均改善 0.196 Å。其余三项平均退化更明显，67 个测试目标的 lDDT 均下降。"),
        ("下一轮验证", "先复评关闭立体化学检查的 lDDT，并定位异常所在残基。下一次选模同时跟踪局部几何与全局结构指标。"),
    ]
    for i, (head, text) in enumerate(groups):
        y = 1.92+i*1.35
        add_box(slide,.65,y,12.0,1.09)
        add_text(slide,head,.87,y+.15,2.38,.56,18,bold=True)
        add_text(slide,text,3.12,y+.15,9.2,.66,16)
    add_text(slide,"当前结论适用于这两份权重与冻结候选。训练配置也有差异，无法单独归因到表征架构。",
             .75,6.38,11.9,.39,15,color="52667B")
    slide.notes_slide.notes_text_frame.text = (
        "总结时强调，两套权重的 C3′ 骨架结果有轻微平均收益，当前数据不足以确立稳定的测试集平均改善。"
        "两套权重的 lDDT 回退都很明确，ABRefine 在测试集上还伴随较低的 TM-score 和 GDT-TS。"
        "两套训练在表征、输出头和损失设置等方面均不同。后续复评先保留默认评分，再补充无立体化学检查版本作诊断。"
    )
    pres.save(folder / "RNA_rank1_FoldBench_四指标汇报.pptx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=EVAL / DEFAULT_RUN)
    parser.add_argument("--archive", type=Path, default=EVAL / f"{DEFAULT_RUN}.tar.gz")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    folder = args.out; figures = folder / "figures"
    figures.mkdir(parents=True,exist_ok=True)
    setup_font()
    pair, stats, raw, viewer = load(args.run,args.archive)
    target = next(row for row in viewer["targets"] if row["split"] == "test" and row["pdb_id"] == "7WII")
    stats.to_csv(folder / "四指标_配对统计与置信区间.tsv", sep="\t", index=False, float_format="%.8f")
    raw.to_csv(folder / "OST_几何诊断逐目标.tsv", sep="\t", index=False)
    overall_plot(stats,figures)
    difference_plot(stats,pair,figures)
    stereo_plot(raw,figures)
    case_plot(args.run,target,figures)
    deck(folder,figures,raw,target)
    print(folder)


if __name__ == "__main__":
    main()
