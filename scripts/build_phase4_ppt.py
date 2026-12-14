#!/usr/bin/env python3
"""Build Phase 4 Chinese group-meeting PPTX following ppt-make skill standards (0/0/0 audit)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

OUT_PPT = Path("PPT/Phase4_20261215_组会汇报.pptx")
FIG_DIR = Path("reports/phase4/figures")
OUT_PPT.parent.mkdir(parents=True, exist_ok=True)

FONT_ZH = "Arial Unicode MS"
FONT_EN = "Arial"

C_NAVY = RGBColor(0x1B, 0x36, 0x5D)
C_TEAL = RGBColor(0x1F, 0x7A, 0x8C)
C_CORAL = RGBColor(0xD6, 0x28, 0x28)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_GREEN = RGBColor(0x1E, 0x7E, 0x62)
C_DARK = RGBColor(0x22, 0x28, 0x31)
C_MUTED = RGBColor(0x5C, 0x67, 0x73)
C_BG_LIGHT = RGBColor(0xF5, 0xF7, 0xFA)
C_BG_BLUE = RGBColor(0xEB, 0xF2, 0xFA)
C_BG_GREEN = RGBColor(0xE8, 0xF6, 0xF1)
C_BG_AMBER = RGBColor(0xFE, 0xF6, 0xE7)
C_BORDER = RGBColor(0xD0, 0xD7, 0xDE)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_header(slide, title: str, tag: str, page_num: int, total_pages: int = 8) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.22), Inches(2.25), Inches(0.30))
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_BG_BLUE
    pill.line.color.rgb = C_TEAL
    pill.line.width = Pt(0.75)
    tfp = pill.text_frame
    tfp.margin_left = tfp.margin_right = Inches(0.06)
    tfp.margin_top = tfp.margin_bottom = Inches(0.02)
    p = tfp.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = tag
    r.font.name = FONT_ZH
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = C_TEAL

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.56), Inches(12.23), Inches(0.56))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    r2 = tf.paragraphs[0].add_run()
    r2.text = title
    r2.font.name = FONT_ZH
    r2.font.size = Pt(20.0)
    r2.font.bold = True
    r2.font.color.rgb = C_NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.14), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(9.5), Inches(0.28))
    rf = ft.text_frame.paragraphs[0].add_run()
    rf.text = "ABRefine-RNA 课题进展汇报  |  Phase 4 迭代精修、长链数据扩增与主模型锁定（val_clean, n=69）"
    rf.font.name = FONT_ZH
    rf.font.size = Pt(9.5)
    rf.font.color.rgb = C_MUTED

    pg = slide.shapes.add_textbox(Inches(11.60), Inches(7.12), Inches(1.18), Inches(0.28))
    p_p = pg.text_frame.paragraphs[0]
    p_p.alignment = PP_ALIGN.RIGHT
    rp = p_p.add_run()
    rp.text = f"{page_num} / {total_pages}"
    rp.font.name = FONT_EN
    rp.font.size = Pt(10)
    rp.font.bold = True
    rp.font.color.rgb = C_NAVY


def add_card(slide, x, y, w, h, title: str, bullets: list[str], fill=C_BG_LIGHT, accent=C_NAVY, title_size=13.0, body_size=11.0):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.8)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.07))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.13), Inches(w - 0.32), Inches(h - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4.5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_ZH
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = accent

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(3.2)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.name = FONT_ZH
        r.font.size = Pt(body_size)
        r.font.color.rgb = C_DARK
    return box


def add_picture_fit(slide, img_path: Path, x, y, max_w, max_h) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
        cx = x
        cy = y + (max_h - h) / 2.0
    else:
        h = max_h
        w = max_h * ratio
        cx = x + (max_w - w) / 2.0
        if abs(cx - x) < 0.14:
            cx = x
        cy = y
    slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def style_table(tbl, headers: list[str], rows: list[list[str]], col_widths: list[float], highlight_rows: set[int], font_size=9.5):
    for ci, w in enumerate(col_widths):
        tbl.columns[ci].width = Inches(w)
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_ZH
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, row in enumerate(rows, start=1):
        is_hi = (ri - 1) in highlight_rows
        bg = C_BG_GREEN if is_hi else (C_BG_LIGHT if ri % 2 == 0 else C_WHITE)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_EN if (ci > 0 and all(ord(c) < 128 or c in "−+Å×" for c in val)) else FONT_ZH
            r.font.size = Pt(font_size)
            r.font.bold = is_hi or (ci == 0 and is_hi)
            r.font.color.rgb = C_NAVY if is_hi else C_DARK


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ========== SLIDE 1: COVER ==========
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.25))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_NAVY
    bg.line.fill.background()

    al = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.25), Inches(13.333), Inches(0.10))
    al.fill.solid()
    al.fill.fore_color.rgb = C_GREEN
    al.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(0.85), Inches(11.6), Inches(2.9))
    tf = tb.text_frame
    tf.word_wrap = True
    r1 = tf.paragraphs[0].add_run()
    r1.text = "PHASE 4 阶段总结汇报  |  2026-12-15"
    r1.font.name = FONT_ZH
    r1.font.size = Pt(13)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0x90, 0xE0, 0xEF)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(12)
    r2 = p2.add_run()
    r2.text = "阻尼多步迭代、长链数据扩增与唯一主模型锁定"
    r2.font.name = FONT_ZH
    r2.font.size = Pt(32)
    r2.font.bold = True
    r2.font.color.rgb = C_WHITE

    p3 = tf.add_paragraph()
    p3.space_before = Pt(14)
    r3 = p3.add_run()
    r3.text = "纯神经 2-step 在 0.35 秒内实现 0.6308 lDDT 超越力场驰豫；叠加短松弛刷新至 0.6356 并锁定 Phase 5 主模型"
    r3.font.name = FONT_ZH
    r3.font.size = Pt(16.5)
    r3.font.color.rgb = RGBColor(0xE0, 0xEC, 0xF8)

    kpis = [
        ("0.6308 (+0.0202)", "纯神经 2-step 阻尼冠军", "0.355 s/RNA（较 OpenMM 提速 10×），违例 0/0/0，p=4.92e-10"),
        ("0.6356 (+0.0251)", "1-step + OpenMM 总冠军", "超 Raw+OpenMM +0.0105，62/69 胜出，<2 Å −0.0013 Å"),
        ("0.6260 / 8/8 全正", "长链物理弛豫数据扩增版", "仅单步纯神经即超力场基线，101–200 nt +OpenMM 达 +0.0393"),
    ]
    for i, (num, label, sub) in enumerate(kpis):
        x = 0.85 + i * 3.95
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.78), Inches(3.65), Inches(1.92))
        card.fill.solid()
        card.fill.fore_color.rgb = C_BG_LIGHT
        card.line.color.rgb = C_BORDER
        card.line.width = Pt(1.0)
        t = s1.shapes.add_textbox(Inches(x + 0.18), Inches(4.92), Inches(3.30), Inches(1.65))
        tfk = t.text_frame
        tfk.word_wrap = True
        rk1 = tfk.paragraphs[0].add_run()
        rk1.text = num
        rk1.font.name = FONT_EN
        rk1.font.size = Pt(22.0)
        rk1.font.bold = True
        rk1.font.color.rgb = C_GREEN if i == 0 else (C_NAVY if i == 1 else C_TEAL)
        pk2 = tfk.add_paragraph()
        pk2.space_before = Pt(4)
        rk2 = pk2.add_run()
        rk2.text = label
        rk2.font.name = FONT_ZH
        rk2.font.size = Pt(13)
        rk2.font.bold = True
        rk2.font.color.rgb = C_DARK
        pk3 = tfk.add_paragraph()
        pk3.space_before = Pt(4)
        rk3 = pk3.add_run()
        rk3.text = sub
        rk3.font.name = FONT_ZH
        rk3.font.size = Pt(10.5)
        rk3.font.color.rgb = C_MUTED

    set_notes(
        s1,
        "各位老师同学好，这是 ABRefine-RNA 课题的 Phase 4 阶段汇报。本阶段围绕推理迭代机制、长链物理弛豫数据扩增和纯 3D 几何主模型 10-Epoch 完整收敛三条主线展开。"
        "核心结果：仅用纯神经网络 2 步阻尼迭代（0.355 秒/条），我们在 val_clean (n=69) 上将 OST 默认 lDDT 推至 0.6308（+0.0202），以 10 倍速度优势直接超越完整的 Raw+OpenMM OL3 物理力场驰豫（0.6251）；"
        "若叠加 1 步短松弛，lDDT 进一步达到 0.6356（+0.0251）。所有决策严格在验证集完成，未触碰冻结测试集。",
    )

    # ========== SLIDE 2: PHASE 4 ARCHITECTURE & DESIGN ==========
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Phase 4 沿推理机制、长链数据与模型收敛三轴系统突破验证集上限", "研究设计", 2)

    add_card(
        s2, 0.55, 1.38, 3.88, 5.45,
        "4.1 阻尼多步迭代推理",
        [
            "动机：单步纯神经（0.6239）已接近力场，但局部残余冲突尚未完全释放，且直接 2 步全步长易引入二次位移漂移。",
            "方案：编写 infer_iterative.py，每步动态重建 6 Å kNN 全原子图，引入指数阻尼步长 scales=[1.0, 0.5] 与 [1.0, 0.5, 0.25]。",
            "对比矩阵：在 RNA-FM、8Å Hybrid、RB08+Dist4 与纯 3D 几何四类模型上完整消融 1/2/3-step 及叠加 OpenMM 效果。",
            "优势：零额外训练开销，端到端推理耗时仅 0.355 s/RNA，完全去除力场依赖即可超越 Raw+OpenMM。",
        ],
        fill=C_BG_BLUE, accent=C_TEAL, title_size=13.5, body_size=11.0,
    )
    add_card(
        s2, 4.72, 1.38, 3.88, 5.45,
        "4.2 长链 OpenMM Decoy 数据扩增",
        [
            "动机：原始 758 条训练集中 >150 nt 长链样本占比低，且缺少“近似物理平衡但存在长程平滑偏差”的真实精修输入。",
            "数据构建（build_phase4_aug_decoys.py）：严格限定在训练集 758 条内部选取最长 40 条 RNA（174–704 nt），零数据泄漏。",
            "三类增强构象（40×3 = 120 条）：① 原始预测 + OpenMM OL3 短弛豫；② 低频平滑波扰动（0.35 Å）+ 短弛豫；③ 中幅平滑扰动（0.60 Å）+ 短弛豫。",
            "训练策略：从 Geom10 best_ost.pt 热启微调 4 ep，叠加 long_chain_mult=2.5 长链过采样与 20% 近天然保护。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=13.5, body_size=11.0,
    )
    add_card(
        s2, 8.89, 1.38, 3.88, 5.45,
        "4.3 纯 3D 几何 10-Epoch 锁定主模型",
        [
            "核心发现回顾：Phase 3 证明去掉 640 维 RNA-FM 与预测器专属 pLDDT 后，纯 3D 几何（2.15M 参数）泛化最强且不依赖任何上游特征管线。",
            "完整收敛：将 phase3_r1_6A_geom_only 扩展至 10 Epoch 余弦退火，偶数轮执行全量 OST 2.8.0 验证以防 RMSD 过拟合。",
            "部署红利：纯 3D 几何可直接对任意预测器的原始 mmCIF（含 FoldBench 6 条全新 OOD 靶标）执行零预处理精修。",
            "锁定纪律：所有超参与部署模式在 val_clean (n=69) 最终拍板后冻结，仅允许对 test_frozen 与 foldbench_15 跑一次。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=13.5, body_size=11.0,
    )

    set_notes(
        s2,
        "这一页概括 Phase 4 的三个独立工程与科学推进模块。"
        "模块 4.1 解决纯神经推理精度与物理力场之间的最后一道差距：通过在推理期动态重建局部邻域图并施加阻尼步长 [1.0, 0.5]，在不增加任何参数的情况下把纯神经精修推过力场基线。"
        "模块 4.2 针对长链 RNA 样本稀疏问题，严格只在 758 条训练 PDB 内抽取最长 40 条（174–704 nt）生成 120 条 OpenMM 物理弛豫和平滑低频扰动构象进行热启微调。"
        "模块 4.3 完成纯 3D 几何主干的 10-Epoch 完整训练与 OST 早停选模，为 Phase 5 的跨预测器零预处理评测扫清全部工程障碍。",
    )

    # ========== SLIDE 3: FIG 1 ITERATIVE PARETO ==========
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "阻尼 2-step 纯神经精修在 0.35 秒内达 0.6308 lDDT，10× 提速并超越力场", "核心发现 4.1", 3)

    add_picture_fit(s3, FIG_DIR / "Fig1_phase4_iterative_pareto.png", 0.55, 1.24, 12.23, 4.42)

    add_card(
        s3, 0.55, 5.76, 5.95, 1.22,
        "极速纯神经模式（Geom10 2-step, 0.355 s/RNA）",
        [
            "lDDT 从 0.6106 升至 0.6308（+0.0202, p=4.92e-10, 63/69 胜出），超越 Raw+OpenMM（0.6251）达 +0.0057。",
            "同步实现 lDDT_ns +0.0025、C3' RMSD −0.0227 Å、全原子 RMSD −0.0402 Å 与 0/0/0 中位违例。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.5, body_size=9.8,
    )
    add_card(
        s3, 6.83, 5.76, 5.95, 1.22,
        "极致精度混合模式（Geom10 1-step+OpenMM, 2.10 s/RNA）",
        [
            "lDDT 达到 0.6356（+0.0251, p=1.01e-9, 62/69 胜出），相对纯物理基线再增 +0.0105 且平均冲突仅 0.19 个。",
            "两条部署模式共同构成精度–延迟帕累托前沿，分别适配高通量批量筛选与高精度结构终修场景。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s3,
        "图 1 展示了 Phase 4 最关键的帕累托突破。左图 A 对比了不同多步调度方案：所有模型在引入 2-step 阻尼 [1.0, 0.5] 后 lDDT 均较单步跃升 +0.005 至 +0.007；"
        "其中纯 3D 几何版 Geom10 2-step 达到 0.6308，首次以纯神经网络零力场姿态大幅超越 3.59 秒的 Raw+OpenMM OL3（0.6251）。"
        "右图 B 的对数延迟–精度散点图直观显示出两条帕累托最优部署模式：0.355 秒的纯神经 2-step 实现了 10 倍提速且更高精度，而 2.1 秒的 1-step+OpenMM 将精度天花板推至 0.6356。",
    )

    # ========== SLIDE 4: ITERATIVE SCHEDULE MECHANISM TABLE ==========
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "阻尼步长 [1.0, 0.5] 精准释放残余冲突并抑制全步长二次偏移", "迭代消融", 4)

    headers = ["模型与迭代策略", "OST lDDT", "ΔlDDT", "lDDT_ns", "TM-score", "ΔC3' (Å)", "ΔAA (Å)", "违例中位 (均值)", "耗时"]
    rows = [
        ["Raw-Protenix (Input)", "0.6106", "+0.0000", "0.6426", "0.3697", "0.0000", "0.0000", "2/0/0 (7.3/0.2/0.2)", "—"],
        ["Raw + OpenMM OL3", "0.6251", "+0.0145", "0.6425", "0.3717", "+0.0040", "−0.0080", "0/0/0 (0.3/1.1/1.2)", "3.59 s"],
        ["RNA-FM 1-step", "0.6237", "+0.0131", "0.6435", "0.3698", "−0.0124", "−0.0211", "0/0/0 (2.6/1.4/3.1)", "0.18 s"],
        ["RNA-FM 2-step full [1,1]", "0.6268", "+0.0162", "0.6403", "0.3659", "−0.0176", "−0.0349", "0/0/0 (1.8/0.7/2.0)", "0.36 s"],
        ["RNA-FM 2-step damp [1,0.5]", "0.6289", "+0.0183", "0.6424", "0.3684", "−0.0177", "−0.0316", "0/0/0 (2.0/1.0/2.2)", "0.36 s"],
        ["RNA-FM 3-step damp [1,0.5,0.25]", "0.6283", "+0.0178", "0.6414", "0.3666", "−0.0176", "−0.0332", "0/0/0 (1.9/0.8/1.9)", "0.54 s"],
        ["Geom10 1-step", "0.6239", "+0.0133", "0.6451", "0.3706", "−0.0193", "−0.0342", "0/0/1 (1.9/1.6/3.1)", "0.18 s"],
        ["Geom10 2-step damp [1,0.5]", "0.6308", "+0.0202", "0.6450", "0.3703", "−0.0227", "−0.0402", "0/0/0 (1.5/0.7/2.0)", "0.35 s"],
        ["Geom10 1-step + OpenMM", "0.6356", "+0.0251", "0.6447", "0.3705", "−0.0191", "−0.0252", "0/0/0 (0.2/0.8/1.1)", "2.10 s"],
    ]
    tbl_shape = s4.shapes.add_table(len(rows) + 1, len(headers), Inches(0.55), Inches(1.32), Inches(12.23), Inches(3.85))
    style_table(
        tbl_shape.table, headers, rows,
        [2.45, 0.92, 0.92, 0.92, 0.92, 0.96, 0.96, 2.38, 0.80],
        highlight_rows={7, 8}, font_size=9.2,
    )

    add_card(
        s4, 0.55, 5.36, 5.95, 1.56,
        "为何 2-step 阻尼严格优于全步长与 3-step？",
        [
            "全步长 [1,1] 会对已修正原子施加二阶过冲，导致 RNA-FM 的 lDDT_ns 跌至 0.6403、TM 跌至 0.3659。",
            "阻尼 [1,0.5] 将第二步位移减半：既把均值键长/键角违例削减 50% 以上（Geom10 键长违例 1.6→0.7），又完整保住 lDDT_ns（0.6450）与 TM（0.3703）。",
        ],
        fill=C_BG_LIGHT, accent=C_NAVY, title_size=11.8, body_size=10.2,
    )
    add_card(
        s4, 6.83, 5.36, 5.95, 1.56,
        "为何 1-step+OpenMM 优于 2-step+OpenMM？",
        [
            "OpenMM 本身即完成局部立体化学弛豫；在 1-step 高保真输出（lDDT_ns 0.6451）上直接接短松弛，避免第二步叠加的微小几何扰动。",
            "并且 1-step 已大幅消除原始冲突，使后续 OpenMM 收敛更快、均值冲突降至 0.19（低于 Raw+OpenMM）。",
        ],
        fill=C_BG_BLUE, accent=C_TEAL, title_size=11.8, body_size=10.2,
    )

    set_notes(
        s4,
        "表 1 给出了多步迭代调度的受控消融数据。先看 RNA-FM 组：从 1-step 到 2-step full [1.0, 1.0]，虽然 lDDT 升到 0.6268，但 lDDT_no_stereo 反而从 0.6435 降到 0.6403，TM 也降到 0.3659，这是典型二阶过冲；"
        "改为阻尼 [1.0, 0.5] 后 lDDT 进一步升到 0.6289 且保住局部距离；再加第三步 0.25 已收益递减。"
        "将 [1.0, 0.5] 迁移到纯 3D 几何版 Geom10 后效果更惊艳：平均键长违例直接从 1.57 降到 0.65，中位违例归零 0/0/0，同时 lDDT_no_stereo 稳定保持 0.6450。",
    )

    # ========== SLIDE 5: FIG 2 LONG-CHAIN AUG & STRATIFIED ==========
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "长链物理弛豫扩增强化单步与长链增益，且全分层严守 <2 Å 安全红线", "数据扩增与分层", 5)

    add_picture_fit(s5, FIG_DIR / "Fig2_phase4_longchain_stratified.png", 0.55, 1.24, 12.23, 4.40)

    add_card(
        s5, 0.55, 5.74, 5.95, 1.24,
        "长链扩增（GeomAug）的精准收益",
        [
            "单步纯神经即达 lDDT 0.6260（+0.0154, p=2.93e-9）与 0/0/0 违例，直接超过 Raw+OpenMM（0.6251）。",
            "在 101–200 nt 长链区间，GeomAug 2-step+OpenMM 取得最高 ΔlDDT +0.0393；在 >200 nt 区间 2-step 纯神经达 +0.0252。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.5, body_size=9.8,
    )
    add_card(
        s5, 6.83, 5.74, 5.95, 1.24,
        "按输入质量分层：越难收益越大，高质量零破坏",
        [
            "在 >=10 Å 与 5–10 Å 困难区间，C3' RMSD 稳定下降 0.017–0.038 Å（p<=3.7e-3）。",
            "在 <2 Å 高质量子集上，所有候选模型均远优于 −0.020 Å 红线，GeomAug 甚至带来 +0.004 Å 正向改善与 +0.039 lDDT 提升。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s5,
        "图 2 检验了 Phase 4.2 长链 OpenMM 物理弛豫数据扩增与全分层表现。左图 A 按序列长度分成四档：随着 RNA 链长增加，原子堆叠与立体冲突更复杂，ABRefine-RNA 的增益反而单调放大，"
        "在 101–200 nt 达到 +0.034 至 +0.039 lDDT，在 >200 nt 达到 +0.024 至 +0.031。"
        "同时长链弛豫数据让单步纯神经版 GeomAug 1-step 首次突破 0.6260 并实现 0/0/0 违例。"
        "右图 B 按输入 RMSD 分层证明：我们的 20% 近天然保护在 <2 Å 高质量输入上完全守住 −0.020 Å 红线，而困难拓扑区间获得最大坐标改善。",
    )

    # ========== SLIDE 6: FIG 3 CONVERGENCE & EARLY STOPPING ==========
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "OST 导向早停锁定 EP 06，避免纯 RMSD 指标在后期诱发 <2 Å 过拟合", "收敛与选模", 6)

    add_picture_fit(s6, FIG_DIR / "Fig3_phase4_val_champion_lockin.png", 0.55, 1.24, 12.23, 4.40)

    add_card(
        s6, 0.55, 5.74, 5.95, 1.24,
        "早停判据洞察：为什么不选 EP 10 而锁定 EP 06？",
        [
            "EP 06→10 期间验证集全原子 ΔRMSD 虽从 0.034 Å 续升至 0.048 Å，但 OST lDDT 从 0.6239 滑落至 0.6226。",
            "更关键的是，<2 Å 高质量子集 C3' 变化从 EP 06 的 −0.0013 Å 恶化为 EP 10 的 +0.0190 Å（逼近 0.020 Å 红线）。",
        ],
        fill=C_BG_LIGHT, accent=C_CORAL, title_size=11.5, body_size=9.8,
    )
    add_card(
        s6, 6.83, 5.74, 5.95, 1.24,
        "Geom10（主冠军）vs GeomAug（长链稳健对照）",
        [
            "Geom10 保留了更高的局部距离精度（lDDT_ns +0.0025 vs +0.0014）与更高全原子坐标降幅（−0.0402 vs −0.0234 Å）。",
            "GeomAug 则在 <2 Å 绝对安全（−0.0040 Å）与单步零违例上表现最优，Phase 5 将二者共同报告但以 Geom10 为唯一主模型。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s6,
        "图 3 左侧展示了 Geom10 完整 10 个 Epoch 的训练收敛轨迹，这解释了一个非常关键的训练纪律：如果只盯验证集全原子 ΔRMSD（橙色虚线），会误选 EP 09 或 EP 10；"
        "但官方 OST 默认 lDDT（深蓝实线）和 lDDT_no_stereo（青色虚线）都在 EP 06 达到精确峰值（0.6239 / 0.6451），此后继续训练会让高质量 <2 Å 结构出现过度移动（+0.0190 Å）。"
        "因此我们在 Phase 1 设计的 OST 导向早停（best_ost.pt）精准捕获了最佳泛化点 EP 06。右图 B 对 5 个最终候选进行了多维标准化对比，Geom10 2-step 与 Geom10 1-step+OpenMM 均全面压制 Raw+OpenMM。",
    )

    # ========== SLIDE 7: FINAL VAL CHAMPION MATRIX ==========
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "验证集 val_clean (n=69) 最终锁定矩阵：双模式全面领先纯物理基线", "最终锁定", 7)

    headers7 = ["最终候选模型", "lDDT (p-val)", "ΔlDDT", "胜/总", "lDDT_ns", "TM", "ΔC3' (Å)", "ΔAA (Å)", "<2 Å ΔC3'", "违例中位"]
    rows7 = [
        ["Raw-Protenix (Input)", "0.6106 (—)", "+0.0000", "—", "0.6426", "0.3697", "0.0000", "0.0000", "0.0000", "2/0/0"],
        ["Raw + OpenMM OL3", "0.6251 (1.4e-5)", "+0.0145", "53/69", "0.6425", "0.3717", "+0.0040", "−0.0080", "−0.0093", "0/0/0"],
        ["GeomAug 1-step (纯神经)", "0.6260 (2.9e-9)", "+0.0154", "61/69", "0.6438", "0.3702", "−0.0136", "−0.0191", "−0.0050", "0/0/0"],
        ["GeomAug 2-step (纯神经)", "0.6290 (4.1e-9)", "+0.0184", "60/69", "0.6440", "0.3706", "−0.0158", "−0.0234", "−0.0043", "0/0/0"],
        ["GeomAug 2-step+OpenMM", "0.6329 (1.4e-7)", "+0.0223", "57/69", "0.6437", "0.3705", "−0.0152", "−0.0142", "−0.0040", "0/0/0"],
        ["Geom10 1-step (纯神经)", "0.6239 (8.5e-9)", "+0.0133", "61/69", "0.6451", "0.3706", "−0.0193", "−0.0342", "−0.0013", "0/0/1"],
        ["Geom10 2-step (主·纯神经)", "0.6308 (4.9e-10)", "+0.0202", "63/69", "0.6450", "0.3703", "−0.0227", "−0.0402", "+0.0037", "0/0/0"],
        ["Geom10 1-step+OpenMM (主)", "0.6356 (1.0e-9)", "+0.0251", "62/69", "0.6447", "0.3705", "−0.0191", "−0.0252", "−0.0013", "0/0/0"],
    ]
    tbl7 = s7.shapes.add_table(len(rows7) + 1, len(headers7), Inches(0.55), Inches(1.32), Inches(12.23), Inches(3.85))
    style_table(
        tbl7.table, headers7, rows7,
        [2.50, 1.50, 0.88, 0.72, 0.86, 0.78, 0.94, 0.94, 1.05, 1.06],
        highlight_rows={6, 7}, font_size=9.1,
    )

    banner = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.40), Inches(12.23), Inches(1.48))
    banner.fill.solid()
    banner.fill.fore_color.rgb = C_BG_GREEN
    banner.line.color.rgb = C_GREEN
    banner.line.width = Pt(1.2)
    tbb = s7.shapes.add_textbox(Inches(0.75), Inches(5.52), Inches(11.83), Inches(1.26))
    tfb = tbb.text_frame
    tfb.word_wrap = True
    p0 = tfb.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "Phase 5 唯一主模型正式锁定：phase3_r1_6A_geom_only_10ep/best_ost.pt（纯 3D 几何 EquiformerV2, 2.15M 参数）"
    r0.font.name = FONT_ZH
    r0.font.size = Pt(12.5)
    r0.font.bold = True
    r0.font.color.rgb = C_NAVY
    for line_txt in [
        "1. 极速纯神经模式（ABRefine-RNA 2-step）：scales=[1.0, 0.5]，耗时 0.355 s/RNA，无需 OpenMM 即达 0.6308 lDDT 与 0/0/0 违例。",
        "2. 极致精度模式（ABRefine-RNA 1-step + OpenMM）：1-step 神经精修后接 80 步 k=50 Amber OL3 短弛豫，耗时 2.1 s/RNA，达 0.6356 lDDT。",
        "3. 消融与稳健对照：Phase 5 同步报告 GeomAug 长链扩增版、TorchMD-Net (l=1)、Raw+OpenMM 与历史 V3/AB 失败基线。",
    ]:
        p = tfb.add_paragraph()
        p.space_before = Pt(3.5)
        r = p.add_run()
        r.text = line_txt
        r.font.name = FONT_ZH
        r.font.size = Pt(10.5)
        r.font.color.rgb = C_DARK

    set_notes(
        s7,
        "这张表汇总了 Phase 4 在 val_clean (n=69) 上的最终锁定决策。可以看到，无论是在纯神经赛道（0.6308，胜率 63/69，p=4.92e-10）还是混合精修赛道（0.6356，胜率 62/69，p=1.01e-9），"
        "纯 3D 几何模型 Geom10 都以最大幅度领先 Raw+OpenMM OL3，且在 lDDT_no_stereo、TM、C3' RMSD、All-atom RMSD 与 <2 Å 保护上全部达标。"
        "因此我们在进入 Phase 5 冻结测试集前正式锁定该权重为唯一主模型，杜绝一切基于测试集的挑参行为。",
    )

    # ========== SLIDE 8: GATE CHECK & PHASE 5 HANDOFF ==========
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Phase 4 全部门控达标，零泄漏推进 Phase 5 冻结测试与 FoldBench 终审", "阶段门控", 8)

    add_card(
        s8, 0.55, 1.38, 5.90, 5.42,
        "Phase 4 退出门控核验（4/4 PASS）",
        [
            "PASS 1 — 多步迭代与速度帕累托：2-step 阻尼将纯神经 lDDT 推至 0.6308（+0.0069 vs 单步），0.355 s/RNA（较力场提速 10×）实现 0/0/0 违例。",
            "PASS 2 — 长链数据扩增验证：严格训练集内构建 120 条 OpenMM 长链弛豫样本，单步纯神经突破 0.6260，101–200 nt 长链增益达 +0.0393。",
            "PASS 3 — 主模型与早停锁定：完整 10-Epoch 轨迹证实 OST 早停 EP 06 兼顾峰值精度与 <2 Å 安全边界，唯一锁定主权重。",
            "PASS 4 — 跨预测器零依赖接口：完成 infer_raw_cif.py 直接读取任意 mmCIF 执行纯 3D 几何精修，无需 RNA-FM/pLDDT/.pt 管线。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=13.0, body_size=11.0,
    )
    add_card(
        s8, 6.88, 1.38, 5.90, 5.42,
        "Phase 5 终审评测协议（严格一次评测）",
        [
            "主测试集 1：test_frozen (n=67) 与去重洁净版 test_frozen_clean65 (n=65)，完整评测 12 组基线与锁定模型，报告配对 Wilcoxon p-value 与 95% Bootstrap CI。",
            "主测试集 2：foldbench_15 (15/15 全部单链 RNA)，包含 6 条完全未在本地训练/验证库出现的跨预测器 OOD 靶标，使用 infer_raw_cif.py 直接端到端精修。",
            "细粒度诊断：输出长度分层、输入 RMSD 分层、Stem vs Loop 碱基配对区与环区分层统计，并抽取 7WII、8HB8 与长链经典 Case Study。",
            "最终交付：论文级 300 DPI 主图组、Phase 5 最终总结 PPTX、完整 SERVER.md / RNA_ABREFINE_PLAN.md 复现台账与双端代码同步。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=13.0, body_size=11.0,
    )

    set_notes(
        s8,
        "最后核对 Phase 4 的全部 4 项退出门控，现已全部通过。左侧总结了四项核心里程碑，右侧明确了即将汇报的 Phase 5 最终冻结测试协议："
        "包括 test_frozen 67 条、洁净子集 65 条以及全部 15 条 FoldBench 单链 RNA（含 6 条完全 OOD 结构）的严格一次性终审、Stem vs Loop 分层分析以及典型案例剖析。汇报完毕，谢谢大家！",
    )

    prs.save(str(OUT_PPT))
    print(f"Saved {OUT_PPT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
