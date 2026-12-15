#!/usr/bin/env python3
"""Build integrated Phase 0-5 Master Group-Meeting PPTX (results-focused, 0/0/0 audit)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

OUT_PPT = Path("PPT/ABRefine_RNA_Phase0-5_组会总汇报_20261215.pptx")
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
C_BG_RED = RGBColor(0xFD, 0xED, 0xED)
C_BORDER = RGBColor(0xD0, 0xD7, 0xDE)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_header(slide, title: str, tag: str, page_num: int, total_pages: int = 12) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.22), Inches(2.45), Inches(0.30))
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
    r2.font.size = Pt(19.5)
    r2.font.bold = True
    r2.font.color.rgb = C_NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.14), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(9.8), Inches(0.28))
    rf = ft.text_frame.paragraphs[0].add_run()
    rf.text = "ABRefine-RNA 组会总汇报  |  Phase 0–5 全周期核心成果整合（2026-12-15）"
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


def add_card(slide, x, y, w, h, title: str, bullets: list[str], fill=C_BG_LIGHT, accent=C_NAVY, title_size=12.0, body_size=10.2):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.8)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.07))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.13), Inches(w - 0.32), Inches(h - 0.21))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(3.5)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_ZH
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = accent

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(2.6)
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
        if abs(cx - x) < 0.22:
            cx = x
        elif abs(cx - (x + 0.16)) < 0.22:
            cx = x + 0.16
        cy = y
    slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def style_table(tbl, headers: list[str], rows: list[list[str]], col_widths: list[float], highlight_rows: set[int], font_size=8.7):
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
            r.font.name = FONT_EN if (ci > 0 and all(ord(c) < 128 or c in "−+Å×·" for c in val)) else FONT_ZH
            r.font.size = Pt(font_size)
            r.font.bold = is_hi
            r.font.color.rgb = C_NAVY if is_hi else C_DARK


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ========== SLIDE 1: COVER (RESULTS-FIRST) ==========
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(4.20))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_NAVY
    bg.line.fill.background()

    al = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.20), Inches(13.333), Inches(0.10))
    al.fill.solid()
    al.fill.fore_color.rgb = C_GREEN
    al.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.55), Inches(0.75), Inches(12.23), Inches(3.05))
    tf = tb.text_frame
    tf.word_wrap = True
    r1 = tf.paragraphs[0].add_run()
    r1.text = "组会总汇报  |  ABREFINE-RNA（PHASE 0–5 全周期整合成果）  |  2026-12-15"
    r1.font.name = FONT_ZH
    r1.font.size = Pt(12.5)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0x90, 0xE0, 0xEF)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(12)
    r2 = p2.add_run()
    r2.text = "ABRefine-RNA：纯 3D 几何 SE(3) 等变与平底物理护栏的单链 RNA 精修框架"
    r2.font.name = FONT_ZH
    r2.font.size = Pt(29.0)
    r2.font.bold = True
    r2.font.color.rgb = C_WHITE

    p3 = tf.add_paragraph()
    p3.space_before = Pt(14)
    r3 = p3.add_run()
    r3.text = "根治历史模型 97% 立体化学崩塌；以 10× 速度与显著统计优势在独立冻结测试集及 FoldBench 全面超越 OpenMM Amber OL3"
    r3.font.name = FONT_ZH
    r3.font.size = Pt(15.5)
    r3.font.color.rgb = RGBColor(0xE0, 0xEC, 0xF8)

    kpis = [
        ("0.6899 (+0.0243)", "test_frozen (67) 总冠军", "1-step+OpenMM，p=3.4e-10；头对头超力场 p=9.8e-4，违例 0/0/0", C_NAVY),
        ("0.6863 / 0.35 s", "纯神经 2-step 极速冠军", "免力场 10× 提速超越 OpenMM；Loop 环区精修达力场 2.3×", C_GREEN),
        ("0.6287 / 6/6 OOD", "FoldBench (15/15) 外推", "零预处理直读原始 mmCIF；6 条全新 OOD 100% 胜出（p=0.022 vs 力场）", C_TEAL),
        ("1,374 → 0/0/0", "立体化学违例彻底归零", "全周期从 0.004 跃升至 0.690；<2 Å 高精结构反降 −0.050 Å", C_AMBER),
    ]
    for i, (num, label, sub, col) in enumerate(kpis):
        x = 0.55 + i * 3.10
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.68), Inches(2.93), Inches(2.12))
        card.fill.solid()
        card.fill.fore_color.rgb = C_BG_LIGHT
        card.line.color.rgb = C_BORDER
        card.line.width = Pt(1.0)
        strip = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(4.68), Inches(2.93), Inches(0.07))
        strip.fill.solid()
        strip.fill.fore_color.rgb = col
        strip.line.fill.background()

        t = s1.shapes.add_textbox(Inches(x + 0.14), Inches(4.84), Inches(2.65), Inches(1.85))
        tfk = t.text_frame
        tfk.word_wrap = True
        rk1 = tfk.paragraphs[0].add_run()
        rk1.text = num
        rk1.font.name = FONT_EN
        rk1.font.size = Pt(19.5)
        rk1.font.bold = True
        rk1.font.color.rgb = col
        pk2 = tfk.add_paragraph()
        pk2.space_before = Pt(4)
        rk2 = pk2.add_run()
        rk2.text = label
        rk2.font.name = FONT_ZH
        rk2.font.size = Pt(12.0)
        rk2.font.bold = True
        rk2.font.color.rgb = C_DARK
        pk3 = tfk.add_paragraph()
        pk3.space_before = Pt(4)
        rk3 = pk3.add_run()
        rk3.text = sub
        rk3.font.name = FONT_ZH
        rk3.font.size = Pt(9.8)
        rk3.font.color.rgb = C_MUTED

    set_notes(
        s1,
        "各位老师同学好，今天向大家汇报 ABRefine-RNA 单链 RNA 三维结构精修课题的 Phase 0 到 Phase 5 总版总结，重点展示最终实测成果与核心科学突破。"
        "先看底部的四项核心数字：在严格无泄漏的独立冻结测试集 test_frozen (67) 上，我们的混合模式达到 0.6899 lDDT，头对头显著击败纯物理力场 OpenMM（p=9.8e-4）；"
        "极速纯神经 2-step 模式仅需 0.35 秒（提速 10 倍）即以 0.6863 超越力场，且柔性 Loop 环区精修幅度是力场的 2.3 倍；在外部 FoldBench 全部 15 条单链 RNA 上零预处理直读 mmCIF 达 0.6287，6 条完全未见 OOD 靶标 100% 胜出。",
    )

    # ========== SLIDE 2: EXECUTIVE OVERVIEW (FIG 4 ROADMAP & 4 BENCHMARKS) ==========
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "结果总览：从 0.004 崩塌到 0/0/0 违例 SOTA，四大独立基准全线一致领先", "成果总览", 2)

    add_picture_fit(s2, Path("reports/phase5/figures/Fig4_phase5_roadmap_evolution.png"), 0.55, 1.24, 12.23, 4.40)

    add_card(
        s2, 0.55, 5.74, 5.95, 1.24,
        "五阶段迭代跃升（Phase 0 → Phase 4）",
        [
            "每一步跃升均来自第一性原理诊断：违例中位数从 1,374（Legacy-AB）压降至 15 → 2 → 1 → 0/0/0。",
            "val_clean OST 默认 lDDT 同步从 0.0042 攀升至 0.6308（纯神经）与 0.6356（+OpenMM）。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.5, body_size=9.8,
    )
    add_card(
        s2, 6.83, 5.74, 5.95, 1.24,
        "零过拟合铁证：四大冻结基准排序 100% 一致",
        [
            "锁定唯一主模型后，在 val_clean (69)、test_frozen (67)、clean65 (65) 与 foldbench_15 (15) 全部维持严格单调优势：",
            "Raw-Protenix < Raw+OpenMM < ABRefine 2-step（纯神经 0.35s）< ABRefine 1-step+OpenMM（总冠军）。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s2,
        "我们先用一张全局图鸟瞰整个课题的结果曲线。左图 A 是 Phase 0 到 Phase 4 在 val_clean 上的演进轨迹：历史模型虽然看似压低了 RMSD，但每条 RNA 留下 737 到 1,374 个立体化学违例，导致官方 OST 默认 lDDT 跌至 0.20 和 0.004；"
        "通过我们设计的平底物理护栏、15 Å 局部距离损失、纯 3D 几何主干和阻尼 2-step 迭代，违例彻底归零，lDDT 突破 0.636。"
        "右图 B 是最关键的防过拟合检验：把在验证集锁定的唯一主模型一次性放到三个完全未见的冻结测试集上，四个数据集呈现出完全一致的阶梯领先。",
    )

    # ========== SLIDE 3: PHASE 0-1 DIAGNOSIS & FOUNDATION ==========
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Phase 0–1 破案与基建：88–91% 掉分源于立体化学违例，构建无泄漏评测与 11.8× 提速底座", "根因诊断", 3)

    add_picture_fit(s3, Path("reports/phase0/figures/Fig1_stereo_lddt_decomposition.png"), 0.55, 1.24, 12.23, 4.35)

    add_card(
        s3, 0.55, 5.68, 5.95, 1.28,
        "Phase 0 双口径诊断与无泄漏数据冻结",
        [
            "关闭立体化学过滤时旧模型仍保留 0.59–0.66 lDDT_no_stereo，开启后暴跌至 0.004–0.256，证明 88.0–91.4% 崩塌由共价键/键角/碰撞违例引起。",
            "全库同源审计剥离 34 条验证重叠，正式冻结 val_clean (69)、test_frozen (67) 与 foldbench_15 (15)。",
        ],
        fill=C_BG_RED, accent=C_CORAL, title_size=11.5, body_size=9.7,
    )
    add_card(
        s3, 6.83, 5.68, 5.95, 1.28,
        "Phase 1 工程与物理底座（Gate 1 一次性通关）",
        [
            "从 758 条训练晶体统计 RNA 刚体共识模板，建立 151,220 个 decoy 索引与全向量化 FP32 批 Kabsch/RNA-RB 模块（6 项单测全过）。",
            "端到端训练 GPU 吞吐提速 11.8×；冒烟验证 C3' RMSD 降 69.9%、lDDT 0.6814→0.8556 且违例 0/0/0。",
        ],
        fill=C_BG_BLUE, accent=C_TEAL, title_size=11.5, body_size=9.7,
    )

    set_notes(
        s3,
        "这一页快速回顾课题起点。Phase 0 用官方 OpenStructure 2.8.0 双口径对照彻底破案：旧模型 88% 到 91.4% 的 lDDT 暴跌并非局部距离变差，而是数百个共价键/键角/碰撞违例触发了 OST 立体化学过滤。"
        "同时我们在 Phase 0–1 清理了 34 条潜在同源泄漏，冻结了独立测试集，并重写了纯向量化 FP32 模块化代码包 abrefine_rna/，将训练提速 11.8 倍，为后续密集消融扫清工程障碍。",
    )

    # ========== SLIDE 4: METHOD OVERVIEW (FULL-WIDTH HORIZONTAL PIPELINE) ==========
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "ABRefine-RNA 核心方法：纯 3D 几何全原子等变精修与 C¹ 平底物理护栏", "方法总览", 4)

    steps = [
        (
            "① 原始 mmCIF 输入",
            "零外部特征依赖",
            [
                "全原子表示（R1，保留全部碱基重原子）",
                "动态构建 6 Å 局部图（k=24, g=10）",
                "剔除 RNA-FM 与 pLDDT，适配任意预测器",
            ],
            C_TEAL, C_BG_BLUE,
        ),
        (
            "② l=2 球谐等变骨干",
            "EquiformerV2（2.15M）",
            [
                "SO(2) 卷积 l=2 球谐角向特征交互",
                "严格 SE(3) 等变输出位移 Δx（误差 1e-8）",
                "感知碱基堆积与非规范氢键三维排布",
            ],
            C_NAVY, C_BG_LIGHT,
        ),
        (
            "③ 物理护栏联合训练",
            "零假梯度 + 局部距离对齐",
            [
                "三维耦合 Huber 替代过冲 Shift(τ=0.8)",
                "15 Å SE(3) 不变局部距离直对 lDDT",
                "C¹ 平底 RNA-RB 护栏 + 20% 近天然保护",
            ],
            C_AMBER, C_BG_AMBER,
        ),
        (
            "④ 双模式推理部署",
            "极速纯神经 / 极致混合",
            [
                "极速版：阻尼 2-step [1.0, 0.5]（0.35 s）",
                "高精版：1-step + OpenMM 短松弛（2.0 s）",
                "前级去张力使 OpenMM 提速 38%、漂移 −15%",
            ],
            C_GREEN, C_BG_GREEN,
        ),
    ]

    for idx, (st_title, st_sub, st_bullets, accent, fill) in enumerate(steps):
        x = 0.55 + idx * 3.12
        card = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.42), Inches(2.85), Inches(3.82))
        card.fill.solid()
        card.fill.fore_color.rgb = fill
        card.line.color.rgb = accent
        card.line.width = Pt(1.2)

        hdr = s4.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.42), Inches(2.85), Inches(0.54))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = accent
        hdr.line.fill.background()
        tfh = hdr.text_frame
        tfh.word_wrap = True
        p_h = tfh.paragraphs[0]
        p_h.alignment = PP_ALIGN.CENTER
        rh = p_h.add_run()
        rh.text = st_title
        rh.font.name = FONT_ZH
        rh.font.size = Pt(12.5)
        rh.font.bold = True
        rh.font.color.rgb = C_WHITE

        tb = s4.shapes.add_textbox(Inches(x + 0.16), Inches(2.06), Inches(2.53), Inches(3.08))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        ps = tf.paragraphs[0]
        ps.space_after = Pt(6)
        rs = ps.add_run()
        rs.text = st_sub
        rs.font.name = FONT_ZH
        rs.font.size = Pt(11.2)
        rs.font.bold = True
        rs.font.color.rgb = accent
        for b in st_bullets:
            pb = tf.add_paragraph()
            pb.space_after = Pt(5.5)
            rb = pb.add_run()
            rb.text = f"• {b}"
            rb.font.name = FONT_ZH
            rb.font.size = Pt(10.3)
            rb.font.color.rgb = C_DARK

        if idx < 3:
            arr = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.89), Inches(3.12), Inches(0.20), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_NAVY
            arr.line.fill.background()

    # Bottom technical specification strip
    spec = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.48), Inches(12.23), Inches(1.42))
    spec.fill.solid()
    spec.fill.fore_color.rgb = C_BG_LIGHT
    spec.line.color.rgb = C_NAVY
    spec.line.width = Pt(1.0)
    tbs = s4.shapes.add_textbox(Inches(0.71), Inches(5.62), Inches(11.91), Inches(1.16))
    tfs = tbs.text_frame
    tfs.word_wrap = True
    r0 = tfs.paragraphs[0].add_run()
    r0.text = "最小完备物理配方关键参数（全部经 Phase 2–4 受控消融逐项锁定）："
    r0.font.name = FONT_ZH
    r0.font.size = Pt(11.8)
    r0.font.bold = True
    r0.font.color.rgb = C_NAVY
    for ln in [
        "• C¹ 平底物理护栏（Flat-Bottom RNA-RB）：移除错误非键角 C4'-C1'-N，容差死区 bond_tol=0.025 Å、angle_tol=0.05 cos、unit_tol=0.05 Å、clash=2.40 Å（干净结构假梯度降 54×，越界畸变罚 83×）。",
        "• 局部距离与选模纪律：15 Å 原子对光滑距离损失（SE(3) 不变误差 1.3e-6，w_dist=4.0）；OST 2.8.0 导向早停锁定 EP 06（best_ost.pt），兼顾峰值精度与 <2 Å 绝对安全。",
    ]:
        p = tfs.add_paragraph()
        p.space_before = Pt(3.5)
        r = p.add_run()
        r.text = ln
        r.font.name = FONT_ZH
        r.font.size = Pt(10.2)
        r.font.color.rgb = C_DARK

    set_notes(
        s4,
        "这一页用横向四步流程概括我们的核心方法。输入端直接读取任意预测器的原始 mmCIF，构建 6 Å 全原子图且不依赖 RNA-FM 或 pLDDT；"
        "主干采用 215 万参数的 l=2 EquiformerV2 输出严格 SE(3) 等变位移；训练端融合耦合 Huber、15 Å SE(3) 不变局部距离损失与我们原创的 C1 平底物理护栏，加 20% 近天然增强；"
        "推理端提供 0.35 秒阻尼 2-step 纯神经和 2.0 秒 1-step+OpenMM 两条实用部署路线。",
    )

    # ========== SLIDE 5: PHASE 2 PHYSICS AUDIT & PARADIGM BREAKTHROUGH ==========
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Phase 2 两大第一性原理破案：平底护栏消除 41× 假梯度，R1 全原子完胜 R2 骨架", "物理突破", 5)

    add_picture_fit(s5, Path("reports/phase2/figures/Fig2_phase2_physics_audit_evolution.png"), 0.55, 1.24, 12.23, 4.38)

    add_card(
        s5, 0.55, 5.72, 5.95, 1.24,
        "破案 1 & 2：解决过冲与 41× 虚假梯度锁死",
        [
            "V1 过冲根源：原版 Shift(τ=0.8) 4:1 解耦模长惩罚强迫输出 2.8 Å 大步幅；改耦合 Huber 后 <2 Å 从 +1.186 Å 逆转为 −0.007 Å。",
            "V2 锁死根源：假非键角 C4'-C1'-N（真值 124.1°）被误设 109.5° 产生 41× 假梯度；平底护栏将 6·angle 降 54× 且畸变罚 83×。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=11.4, body_size=9.7,
    )
    add_card(
        s5, 6.83, 5.72, 5.95, 1.24,
        "范式对决（R1 全原子 vs R2 8 原子骨架 vs R3 纯物理）",
        [
            "R1 全原子 V3 首次实现无松弛全面超越 Protenix（0.6134），叠加 OpenMM 达 0.6292 显著超越 Raw+OpenMM（0.6251）。",
            "R2 骨架重建因缺乏碱基重原子视觉，即使叠加坡度力场（0.6224）仍低于纯物理基线，正式锁定全原子 R1。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.4, body_size=9.7,
    )

    set_notes(
        s5,
        "Phase 2 是方法论最核心的转折点。左图 A 的反向传播梯度审计直接揭开了早期模型学不动的物理真相：旧版刚体损失因为包含错误非键角 C4'-C1'-N=109.5°（晶体真实分布是 124.1°），"
        "在完全干净的结构上产生了 0.607 的假梯度，是坐标精修梯度的 41 倍！移除假角并升级为 C1 平底二次死区后，干净输入上的假梯度骤降 54 倍，而真实畸变时护栏飙升 83 倍。"
        "右图 B 显示 R1 从 V1 (0.422) → V2 (0.473) → V3 (0.6134 纯神经 / 0.6292 +OpenMM) 完成质变，并淘汰了缺碱基视觉的 R2 骨架路线。",
    )

    # ========== SLIDE 6: PHASE 3 ABLATIONS (FEATURE, BACKBONE, PROTECTION) ==========
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Phase 3 受控单因素消融：纯 3D 几何反超全特征，l=2 骨干完胜 l=1，揭示门控陷阱", "消融实证", 6)

    add_picture_fit(s6, Path("reports/phase3/figures/Fig2_phase3_feature_backbone.png"), 0.55, 1.24, 12.23, 4.38)

    add_card(
        s6, 0.55, 5.72, 3.92, 1.24,
        "特征消融：纯 3D 几何最强",
        [
            "去掉 640-d RNA-FM 与预测器专属 pLDDT 反而取得更优泛化（0.6227, TM 0.3712, <2 Å −0.008 Å），且获得零预处理跨预测器通用能力。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.2, body_size=9.5,
    )
    add_card(
        s6, 4.70, 5.72, 3.92, 1.24,
        "骨干对照：l=2 球谐不可替代",
        [
            "l=1 TorchMD-Net（2.03M, 48 samp/s）虽快 7× 但未能超越输入（0.6021），落后 l=2 EqV2 达 −0.0113 lDDT。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.2, body_size=9.5,
    )
    add_card(
        s6, 8.85, 5.72, 3.93, 1.24,
        "负消融警示：逐原子门控剪切共价键",
        [
            "对每个原子单独乘 pLDDT 衰减系数会撕裂共价键（0.5583, Viol 2/5/2）；20% 近天然增强无痛解决 <2 Å 保护。",
        ],
        fill=C_BG_RED, accent=C_CORAL, title_size=11.2, body_size=9.5,
    )

    set_notes(
        s6,
        "Phase 3 完成了五大维度的受控单因素消融，这张图浓缩了最具启发性的三个结论。"
        "第一，左图 A 证明在 758 条训练 RNA 规模下，引入高维 RNA-FM 和预测器特定 pLDDT 并未带来更好泛化，纯 3D 几何版反而全面领先且彻底摆脱特征管线依赖。"
        "第二，右图 B 证明 l=2 球谐等变交互是 RNA 碱基平面与磷酸骨架精细精修的刚需，l=1 TorchMD-Net 无法替代。"
        "第三，逐原子置信度门控因为相邻共价原子衰减不一致直接剪切共价键，导致 lDDT 跌至 0.5583，而 20% 近天然训练增强优雅地守住了 <2 Å 红线。",
    )

    # ========== SLIDE 7: PHASE 4 ITERATIVE PARETO BREAKTHROUGH ==========
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Phase 4 推理帕累托突破：阻尼 2-step 纯神经 0.35 秒达 0.6308，10× 提速超越力场", "迭代与加速", 7)

    add_picture_fit(s7, Path("reports/phase4/figures/Fig1_phase4_iterative_pareto.png"), 0.55, 1.24, 12.23, 4.38)

    add_card(
        s7, 0.55, 5.72, 5.95, 1.24,
        "阻尼步长 [1.0, 0.5] 精准释放残余冲突",
        [
            "动态重建全原子图并减半第二步步幅，消除全步长 [1.0, 1.0] 的二阶过冲；Geom10 2-step 在 val_clean 达 0.6308（+0.0202，63/69 胜，0/0/0 违例）。",
            "0.355 s/RNA 较完整 OpenMM（3.59 s, 0.6251）提速 10× 且精度再高 +0.0057。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.4, body_size=9.7,
    )
    add_card(
        s7, 6.83, 5.72, 5.95, 1.24,
        "长链物理弛豫扩增 + OST 早停锁定唯一主模型",
        [
            "训练集内 40 条最长 RNA（174–704 nt）×3 物理弛豫扩增将单步纯神经推至 0.6260（0/0/0 违例），101–200 nt 长链增益达 +0.0393。",
            "10-Epoch 收敛轨迹证实 OST 早停 EP 06 兼顾最高精度（1-step+OMM 0.6356）与 <2 Å 安全（−0.0013 Å），唯一锁定进入 Phase 5。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.4, body_size=9.7,
    )

    set_notes(
        s7,
        "Phase 4 攻克了纯神经网络如何正面超越完整物理力场的问题。左图 A 显示所有模型在引入阻尼 2-step [1.0, 0.5] 后 lDDT 均较单步再涨 +0.005 至 +0.007，"
        "其中纯 3D 几何版 Geom10 2-step 达到 0.6308 且违例彻底归零。右图 B 的精度–延迟帕累托图清楚标示出两条最优部署模式：0.355 秒极速纯神经与 2.1 秒高精混合模式（0.6356），"
        "所有决策严格在 val_clean 完成并锁定 EP 06 主权重进入 Phase 5 冻结终测。",
    )

    # ========== SLIDE 8: PHASE 5 TEST_FROZEN MAIN RESULT ==========
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "独立冻结测试集（test_frozen, n=67）：双模式全面显著击败纯物理力场", "终测核心结果", 8)

    add_picture_fit(s8, Path("reports/phase5/figures/Fig1_phase5_test_frozen_main.png"), 0.55, 1.24, 12.23, 4.38)

    add_card(
        s8, 0.55, 5.72, 5.95, 1.24,
        "纯神经 2-step（0.35 s）正面击败 OpenMM（3.59 s）",
        [
            "lDDT 0.6863 vs 0.6843（+0.0206 vs 输入，p=1.0e-8），并在 lDDT_ns（+0.0022，p=7.8e-5）、C3'（−0.0124 Å，p=5.6e-5）与全原子 RMSD（−0.0303 Å，p=4.2e-10，60/67 胜）全面碾压纯力场。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.4, body_size=9.7,
    )
    add_card(
        s8, 6.83, 5.72, 5.95, 1.24,
        "1-step+OpenMM 总冠军：头对头配对检验全线显著",
        [
            "达 0.6899（+0.0243, p=3.4e-10, 54/67 胜）；头对头超 Raw+OpenMM：lDDT +0.0056 (p=9.8e-4)、lDDT_ns +0.0019 (p=5.2e-6)、C3' −0.0093 Å (p=1.1e-4)、AA −0.0192 Å (p=9.8e-9)。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.4, body_size=9.7,
    )

    set_notes(
        s8,
        "现在展示最核心的独立冻结测试集 test_frozen (n=67) 一次性终审结果。左图 A 是 9 组模型的 lDDT 总榜：历史基线 AB-e06 和 V3-e49 崩塌在 0.0216 和 0.2558；"
        "TorchMD-Net 对照停在 0.6671（p=0.244 不显著）；而我们的纯神经 2-step 以 0.6863 超越 Raw+OpenMM（0.6843），1-step+OpenMM 更达到 0.6899。"
        "右图 B 的多维对比非常犀利：纯物理力场 OpenMM 对 lDDT_no_stereo 几乎零增益且显著恶化全原子 RMSD（+0.0038 Å, p=1.1e-4），而我们的双模式在全部五项指标上同步正向且统计显著超越力场。",
    )

    # ========== SLIDE 9: UNIFIED BENCHMARK MASTER TABLE ==========
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "全基准终审主表：test_frozen (67/65) 与 foldbench_15 (15/15) 完整定量对比", "终审总表", 9)

    headers9 = ["基准与模型（锁定权重一次终审）", "lDDT ↑ (p vs In)", "lDDT_ns ↑", "TM ↑", "GDT ↑", "C3' ↓ (Å)", "AA ↓ (Å)", "<2 Å ΔC3'", "违例均值 (c/b/a)", "耗时"]
    rows9 = [
        ["[TF-67] Raw-Protenix (输入)", "0.6656 (—)", "0.6920", "0.4617", "0.5253", "11.2951", "11.3297", "0.000", "12.5 / 0.2 / 0.2", "—"],
        ["[TF-67] Legacy-AB / V3 (旧模型)", "0.022 / 0.256", "0.627 / 0.657", "0.420", "0.489", "11.099", "11.107", "+0.466", "801 / 1025 / 558", "—"],
        ["[TF-67] TorchMD-Net (l=1 对照)", "0.6671 (NS)", "0.6941", "0.4609", "0.5264", "11.2822", "11.3068", "−0.015", "7.8 / 7.4 / 1.9", "0.08 s"],
        ["[TF-67] Raw + OpenMM OL3", "0.6843 (2.2e-7)", "0.6922", "0.4599", "0.5258", "11.2890", "11.3334*", "−0.063", "0.6 / 2.7 / 2.1", "3.59 s"],
        ["[TF-67] ABRefine 2-step (纯神经)", "0.6863 (1.0e-8)", "0.6944", "0.4606", "0.5264", "11.2767", "11.3031", "−0.047", "2.4 / 1.7 / 3.3", "0.35 s"],
        ["[TF-67] ABRefine 1-step+OpenMM", "0.6899 (3.4e-10)", "0.6941", "0.4612", "0.5272", "11.2797", "11.3142", "−0.050", "0.3 / 1.1 / 1.8", "2.40 s"],
        ["[TF-65] clean65: In → OMM → 主模型", "0.664→0.682→0.688", "0.6924", "0.4474", "0.5213", "11.0195", "11.0645", "−0.050", "0.3 / 1.1 / 1.8", "2.40 s"],
        ["[FB-15] Raw-Protenix (含 6 OOD)", "0.5911 (—)", "0.6379", "0.3557", "0.4277", "15.9327", "12.2796", "—", "13.3 / 0.1 / 0.1", "—"],
        ["[FB-15] Raw + OpenMM OL3", "0.6176 (0.076 NS)", "0.6372", "0.3567", "0.4277", "15.9296", "12.2882*", "—", "0.7 / 3.0 / 2.9", "2.89 s"],
        ["[FB-15] ABRefine 2-step (纯神经)", "0.6197 (2.2e-3)", "0.6386", "0.3577", "0.4293", "15.9221", "12.0918", "—", "2.2 / 0.9 / 3.0", "0.38 s"],
        ["[FB-15] ABRefine 1-step+OpenMM", "0.6287 (3.2e-3)", "0.6381", "0.3568", "0.4291", "15.9243", "12.1052", "—", "0.1 / 0.5 / 1.1", "2.00 s"],
    ]
    tbl9 = s9.shapes.add_table(len(rows9) + 1, len(headers9), Inches(0.55), Inches(1.26), Inches(12.23), Inches(4.56))
    style_table(
        tbl9.table, headers9, rows9,
        [2.68, 1.56, 0.94, 0.72, 0.72, 0.86, 0.90, 0.84, 2.22, 0.79],
        highlight_rows={4, 5, 9, 10}, font_size=8.4,
    )

    banner9 = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.96), Inches(12.23), Inches(0.96))
    banner9.fill.solid()
    banner9.fill.fore_color.rgb = C_BG_BLUE
    banner9.line.color.rgb = C_TEAL
    banner9.line.width = Pt(1.0)
    tbb9 = s9.shapes.add_textbox(Inches(0.75), Inches(6.08), Inches(11.83), Inches(0.76))
    tfb9 = tbb9.text_frame
    tfb9.word_wrap = True
    r0 = tfb9.paragraphs[0].add_run()
    r0.text = "协同物理红利（*Raw+OpenMM 在两套测试集上全原子 RMSD 均显著恶化）："
    r0.font.name = FONT_ZH
    r0.font.size = Pt(10.8)
    r0.font.bold = True
    r0.font.color.rgb = C_NAVY
    p1 = tfb9.add_paragraph()
    p1.space_before = Pt(3)
    r1 = p1.add_run()
    r1.text = "• 神经前级已消除大部分局部立体张力，使后续 OpenMM 耗时缩减 38%（2.89→1.78 s）、均值违例比 Raw+OpenMM 再降 50–85%（FoldBench 仅 0.1/0.5/1.1）。"
    r1.font.name = FONT_ZH
    r1.font.size = Pt(10.0)
    r1.font.color.rgb = C_DARK

    set_notes(
        s9,
        "这一页把 test_frozen 67 条、去重洁净版 clean65 以及 FoldBench 15 条的全部硬指标浓缩进一张总表，方便老师们直接核对每个数字。"
        "两个非常亮眼的细节：第一，Raw+OpenMM 在两套测试集上全原子 RMSD 都显著变差，而我们的纯神经 2-step 与混合模式全部正向改善；"
        "第二，先经神经网络精修再跑 OpenMM，不仅精度显著更高，而且因为前级提前清除了大部分立体张力，OpenMM 自身收敛提速 38%，最终残余违例均值只有 Raw+OpenMM 的六分之一到二分之一。",
    )

    # ========== SLIDE 10: BIOPHYSICAL STRATIFICATION & STEM VS LOOP ==========
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "生物物理分层剖析：>200 nt 长链收益最高，柔性 Loop 环区降幅达力场 2.3×", "分层与机理", 10)

    add_picture_fit(s10, Path("reports/phase5/figures/Fig2_phase5_stratified_stem_loop.png"), 0.55, 1.24, 12.23, 4.38)

    add_card(
        s10, 0.55, 5.72, 3.92, 1.24,
        "长链扩展性（>200 nt, n=19）",
        [
            "lDDT 增益高达 +0.0347 (p=1.3e-4)，大幅领先力场 (+0.0266)；C3' RMSD 降幅 −0.0119 Å 为力场 (−0.0018) 的 6.6×。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.2, body_size=9.5,
    )
    add_card(
        s10, 4.70, 5.72, 3.92, 1.24,
        "全质量区间安全正收益",
        [
            "2–5 Å、5–10 Å 与 >=10 Å 区间 C3' 降幅达力场的 4–7×；高精 <2 Å 子集依然正向降低 0.047–0.050 Å。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=11.2, body_size=9.5,
    )
    add_card(
        s10, 8.85, 5.72, 3.93, 1.24,
        "Stem vs Loop 机理发现",
        [
            "刚性配对螺旋 Stem 保持稳健（−0.005 Å）；高柔性未配对 Loop 环区 2-step 纯神经降 −0.0475 Å (p=1.2e-3)，达力场 2.3×！",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.2, body_size=9.5,
    )

    set_notes(
        s10,
        "为什么 ABRefine-RNA 能持续超越物理力场？图 2 的三维生物物理分层给出了清晰答案。"
        "左图 A 显示在局部堆叠最复杂的 >200 nt 长链上我们的收益最大（+0.035 lDDT，C3' 降幅是力场 6.6 倍）；"
        "中图 B 显示在 2–5 Å、5–10 Å 和 >=10 Å 区间坐标降幅全面领先且 <2 Å 零回退；"
        "右图 C 的 Stem vs Loop 分层最能说明物理本质：Protenix 对碱基配对双螺旋（Stem）预测较准，误差主要集中在高柔性未配对环区（Loop），而我们的全原子 l=2 等变网络在 Loop 区实现了 −0.0475 Å 精修，是经典力场的 2.3 倍！",
    )

    # ========== SLIDE 11: FOLDBENCH 15/15 OOD GENERALIZATION ==========
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "FoldBench 15/15 零预处理外推终审：6 条全新 OOD 靶标 100% 胜出", "跨预测器 OOD", 11)

    add_picture_fit(s11, Path("reports/phase5/figures/Fig3_phase5_foldbench15.png"), 0.55, 1.24, 12.23, 4.38)

    add_card(
        s11, 0.55, 5.72, 5.95, 1.24,
        "6 条全新 OOD 靶标 6/6 全胜（零特征管线依赖）",
        [
            "纯 3D 几何通过 infer_raw_cif.py 直接读取官方原始 mmCIF，无需 RNA-FM、pLDDT 或任何 .pt 预处理。",
            "6 条本地从未出现的 OOD RNA（9BUN +0.089、8FB3 +0.090 纯神经、8UTG +0.082、8FZA +0.026、8XZR +0.022、8V1I +0.002）100% 正增益！",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.4, body_size=9.7,
    )
    add_card(
        s11, 6.83, 5.72, 5.95, 1.24,
        "对比纯物理力场：Raw+OpenMM 不显著，ABRefine 全线显著",
        [
            "Raw+OpenMM 仅胜 7/15（p=0.076 NS），在 8FZA [OOD] 反跌 −0.019；全原子 RMSD 显著变差（+0.0086 Å, p=5.4e-3）。",
            "ABRefine 1-step+OpenMM 达 0.6287（+0.0375, p=3.2e-3），头对头超力场 +0.0111（p=0.022, 12/15 胜）且纯神经 2-step 也达 p=2.2e-3。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.4, body_size=9.7,
    )

    set_notes(
        s11,
        "图 3 是我们在外部 FoldBench 全部 15 条单链 RNA 上的真实跨预测器实战成绩。因为去掉了所有预测器专属特征，我们的模型可以直接吃任意原始 mmCIF。"
        "大家看左图红标的 6 条完全未见 OOD 靶标：6 条全部正向提升，最高单条飙升 +0.090，而在 OpenMM 反向拉坏 −0.019 的 8FZA 上我们逆势涨了 +0.026。"
        "看右图总评：纯力场在 FoldBench 上统计不显著（p=0.076），而我们的单步纯神经、2-step 纯神经以及 1-step+OpenMM（0.6287）全部显著，头对头再胜力场 +0.0111（p=0.022）！",
    )

    # ========== SLIDE 12: CASE STUDIES, BOUNDARIES & NEXT STEPS ==========
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "代表性案例剖析、诚实物理边界与下一代研究展望", "案例与展望", 12)

    add_card(
        s12, 0.55, 1.34, 3.92, 3.62,
        "案例 1 — 力场原地踏步，纯神经破局",
        [
            "9KGG（267 nt 长链；test_frozen）：Raw+OpenMM 停在 0.652（+0.000）；ABRefine 2-step 纯神经跃至 0.736（+0.084）！",
            "9G4R（47 nt；test_frozen）：OpenMM 0.479（+0.000）；ABRefine 2-step 纯神经达 0.572（+0.093）！",
            "7WIA（50 nt；FoldBench）：OpenMM 0.704（+0.000）；ABRefine 1-step+OMM 达 0.762（+0.058），跳出力场局部势阱。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.8, body_size=9.9,
    )
    add_card(
        s12, 4.70, 1.34, 3.92, 3.62,
        "案例 2 — 力场掉分逆转与 OOD 大胜",
        [
            "8FZA（OOD；FoldBench）：OpenMM 跌 −0.019（0.371→0.352）；ABRefine 2-step 逆势升至 0.397（+0.026）。",
            "9E74（255 nt；test_frozen）：OpenMM 跌 −0.015；ABRefine 升至 0.550（+0.039 vs OMM）且 C3' 降 0.060 Å。",
            "8HB8（FoldBench）跃升 +0.083（0.371→0.454）；高精 9X6B（1.92 Å）稳增、9OD4（1.99 Å）C3' 再降 0.263 Å。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.8, body_size=9.9,
    )
    add_card(
        s12, 8.85, 1.34, 3.93, 3.62,
        "案例 3 — 诚实物理边界与局限",
        [
            "7WII（FoldBench）：输入已较平滑（lDDT=0.778, C3'=3.93 Å），OpenMM（0.777）与 ABRefine（0.774, −0.004）均处于平台期。",
            "全局折叠极限：当前 6 Å 局部精修单步步幅 ~0.2–0.5 Å，定位为局部几何、Loop 与立体化学修复，对 >20 Å 拓扑错误无法执行全局重折叠（TM 稳而不降）。",
            "案例 CIF 已全量归档，可直接用 PyMOL 渲染三维叠加对比图。",
        ],
        fill=C_BG_RED, accent=C_CORAL, title_size=11.8, body_size=9.9,
    )

    outlook = s12.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.18), Inches(12.23), Inches(1.74))
    outlook.fill.solid()
    outlook.fill.fore_color.rgb = C_BG_AMBER
    outlook.line.color.rgb = C_AMBER
    outlook.line.width = Pt(1.1)
    tbo = s12.shapes.add_textbox(Inches(0.71), Inches(5.32), Inches(11.91), Inches(1.50))
    tfo = tbo.text_frame
    tfo.word_wrap = True
    r0 = tfo.paragraphs[0].add_run()
    r0.text = "课题圆满收官与下一步推进方向（论文投稿 & 下一代模型）："
    r0.font.name = FONT_ZH
    r0.font.size = Pt(12.2)
    r0.font.bold = True
    r0.font.color.rgb = C_NAVY
    for ln in [
        "1. 论文与开源冲刺：已完备 15 张 300-DPI 主图、6 项单测与全量复现台账，横向补齐 RhoFold+ / Boltz-1 / DRfold2 跨预测器评估即可成稿。",
        "2. 架构升级方向：将平底物理护栏拓展至多链 RNA 与 RNA–蛋白质复合物界面，并在前端耦合粗粒度二级结构约束或 SE(3) Flow Matching 突破全局重折叠天花板。",
        "3. 工程资产：全部代码（abrefine_rna/）、数据清单、锁定权重与 6 套 0/0/0 审计 PPTX 均已双端同步归档。",
    ]:
        p = tfo.add_paragraph()
        p.space_before = Pt(3.5)
        r = p.add_run()
        r.text = ln
        r.font.name = FONT_ZH
        r.font.size = Pt(10.3)
        r.font.color.rgb = C_DARK

    set_notes(
        s12,
        "最后一页用三组典型结构案例和诚实边界为汇报收尾：既有 9KGG、9G4R 和 7WIA 这类力场卡死而纯神经强势跃升 +0.06 至 +0.09 的案例，"
        "也有 8FZA 和 9E74 这类力场反向掉分而我们逆势挽救的案例，同时也坦诚说明了 7WII 平台期和 >20 Å 全局拓扑重折叠的物理边界。"
        "底部总结了论文成稿和下一步向多链复合物与全局流匹配扩展的路线图。汇报完毕，感谢各位老师和同学，欢迎提问交流！",
    )

    prs.save(str(OUT_PPT))
    print(f"Saved {OUT_PPT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
