#!/usr/bin/env python3
"""Build Phase 5 Final Thesis-Grade Chinese Presentation following ppt-make skill standards (0/0/0 audit)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

OUT_PPT = Path("PPT/Phase5_20261215_最终总结汇报.pptx")
FIG_DIR = Path("reports/phase5/figures")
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


def add_header(slide, title: str, tag: str, page_num: int, total_pages: int = 11) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.22), Inches(2.35), Inches(0.30))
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
    r2.font.size = Pt(19.8)
    r2.font.bold = True
    r2.font.color.rgb = C_NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.14), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(9.8), Inches(0.28))
    rf = ft.text_frame.paragraphs[0].add_run()
    rf.text = "ABRefine-RNA 课题终期总结汇报  |  Phase 0–5 全流程闭环与独立冻结测试终审（2026-12-15）"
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


def add_card(slide, x, y, w, h, title: str, bullets: list[str], fill=C_BG_LIGHT, accent=C_NAVY, title_size=12.5, body_size=10.5):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(0.8)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.07))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.12), Inches(w - 0.32), Inches(h - 0.20))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4.0)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT_ZH
    r0.font.size = Pt(title_size)
    r0.font.bold = True
    r0.font.color.rgb = accent

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(2.8)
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
        if abs(cx - x) < 0.20:
            cx = x
        elif abs(cx - (x + 0.16)) < 0.20:
            cx = x + 0.16
        cy = y
    slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def style_table(tbl, headers: list[str], rows: list[list[str]], col_widths: list[float], highlight_rows: set[int], font_size=9.0):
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

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(0.78), Inches(11.6), Inches(3.05))
    tf = tb.text_frame
    tf.word_wrap = True
    r1 = tf.paragraphs[0].add_run()
    r1.text = "ABREFINE-RNA 课题终期总结汇报（PHASE 0–5 全闭环）  |  2026-12-15"
    r1.font.name = FONT_ZH
    r1.font.size = Pt(13)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0x90, 0xE0, 0xEF)

    p2 = tf.add_paragraph()
    p2.space_before = Pt(12)
    r2 = p2.add_run()
    r2.text = "面向单链 RNA 三维结构精修的纯 3D 几何等变与物理护栏框架"
    r2.font.name = FONT_ZH
    r2.font.size = Pt(31)
    r2.font.bold = True
    r2.font.color.rgb = C_WHITE

    p3 = tf.add_paragraph()
    p3.space_before = Pt(14)
    r3 = p3.add_run()
    r3.text = "根治历史模型 97% 立体化学崩塌；在冻结测试集（n=67）与 FoldBench（15/15, 6/6 OOD）全面显著超越 OpenMM Amber OL3"
    r3.font.name = FONT_ZH
    r3.font.size = Pt(16.0)
    r3.font.color.rgb = RGBColor(0xE0, 0xEC, 0xF8)

    kpis = [
        ("0.6899 (+0.0243)", "test_frozen (n=67) 总冠军", "1-step+OpenMM，p=3.4e-10；超 Raw+OpenMM +0.0056 (p=9.8e-4)，违例 0/0/0"),
        ("0.6863 / 0.35 s", "纯神经 2-step 极速冠军", "免力场、较 OpenMM 提速 10× 即超越力场；Loop 环区降幅达力场 2.3×"),
        ("0.6287 / 6/6 OOD", "FoldBench (15/15) 跨预测器终审", "零预处理直接精修 mmCIF，+0.0375 (p=3.2e-3)，超力场 +0.0111 (p=0.022)"),
    ]
    for i, (num, label, sub) in enumerate(kpis):
        x = 0.85 + i * 3.95
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(4.78), Inches(3.65), Inches(1.94))
        card.fill.solid()
        card.fill.fore_color.rgb = C_BG_LIGHT
        card.line.color.rgb = C_BORDER
        card.line.width = Pt(1.0)
        t = s1.shapes.add_textbox(Inches(x + 0.18), Inches(4.92), Inches(3.30), Inches(1.68))
        tfk = t.text_frame
        tfk.word_wrap = True
        rk1 = tfk.paragraphs[0].add_run()
        rk1.text = num
        rk1.font.name = FONT_EN
        rk1.font.size = Pt(21.5)
        rk1.font.bold = True
        rk1.font.color.rgb = C_NAVY if i == 0 else (C_GREEN if i == 1 else C_TEAL)
        pk2 = tfk.add_paragraph()
        pk2.space_before = Pt(4)
        rk2 = pk2.add_run()
        rk2.text = label
        rk2.font.name = FONT_ZH
        rk2.font.size = Pt(12.8)
        rk2.font.bold = True
        rk2.font.color.rgb = C_DARK
        pk3 = tfk.add_paragraph()
        pk3.space_before = Pt(4)
        rk3 = pk3.add_run()
        rk3.text = sub
        rk3.font.name = FONT_ZH
        rk3.font.size = Pt(10.2)
        rk3.font.color.rgb = C_MUTED

    set_notes(
        s1,
        "各位老师同学好，这是 ABRefine-RNA 课题的终期总结汇报，系统复盘我们从 Phase 0 根因诊断到 Phase 5 独立冻结测试集终审的完整科研闭环。"
        "我们在严格无泄漏的 test_frozen (67) 与外部 FoldBench (15/15) 全部单链 RNA 上验证了纯 3D 几何 SE(3) 等变精修框架：纯神经 2-step 阻尼模式仅用 0.35 秒即可零违例超越完整的 OpenMM Amber OL3 物理力场，"
        "叠加短松弛后在 test_frozen 达到 0.6899（超力场 +0.0056, p=9.8e-4），在 FoldBench 达到 0.6287（超力场 +0.0111, p=0.022）且 6 条完全未见 OOD 靶标 100% 胜出。",
    )

    # ========== SLIDE 2: PROBLEM & PHASE 0 DIAGNOSIS ==========
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Phase 0 根因诊断揭露：立体化学违例导致历史模型 OST lDDT 崩塌 88–91%", "问题与诊断", 2)

    headers2 = ["历史模型 / 基准", "数据集", "OST 默认 lDDT", "lDDT_no_stereo", "立体化学掉分占比", "C3' RMSD (Å)", "违例中位 (clash/bond/angle)"]
    rows2 = [
        ["Raw-Protenix (输入)", "test_frozen (67)", "0.6656", "0.6920", "—", "11.2951", "2 / 0 / 0"],
        ["Legacy-V3-e49 (TorchMD)", "test_frozen (67)", "0.2558 (−0.410)", "0.6569 (−0.035)", "91.4%", "11.2451", "140 / 250 / 144"],
        ["Legacy-AB-e06 (纯 L2)", "test_frozen (67)", "0.0216 (−0.644)", "0.6270 (−0.065)", "89.9%", "11.0989", "258 / 496 / 212"],
        ["Raw-Protenix (输入)", "val_clean (69)", "0.6106", "0.6426", "—", "11.2538", "2 / 0 / 0"],
        ["Legacy-AB-e06 (纯 L2)", "val_clean (69)", "0.0042 (−0.606)", "0.5747 (−0.068)", "88.8%", "11.0683", "495 / 548 / 331"],
    ]
    tbl2 = s2.shapes.add_table(len(rows2) + 1, len(headers2), Inches(0.55), Inches(1.32), Inches(12.23), Inches(2.55))
    style_table(tbl2.table, headers2, rows2, [2.45, 1.48, 1.58, 1.50, 1.55, 1.35, 2.32], highlight_rows=set(), font_size=9.5)

    add_card(
        s2, 0.55, 4.12, 5.95, 2.78,
        "双模式 OpenStructure 2.8.0 诊断结论",
        [
            "假象破除：历史模型看似降低了 C3' RMSD（11.30→11.10 Å），但在官方 OST 默认模式下每条 RNA 产生数百个键长/键角/立体冲突违例，被 OST 直接滤除导致 lDDT 归零（0.0216）。",
            "核心矛盾：单靠坐标回归损失会沿着均值方向收缩原子，撕裂核酸刚体共价几何与碱基平面性。",
            "评测规范确立：全项目统一以官方 OpenStructure 2.8.0 默认立体化学检查 lDDT 为第一指标，同步监控 lDDT_no_stereo、TM、GDT-TS、C3'/AA RMSD 与 <2 Å 防退化红线。",
        ],
        fill=C_BG_RED, accent=C_CORAL, title_size=12.5, body_size=10.5,
    )
    add_card(
        s2, 6.83, 4.12, 5.95, 2.78,
        "严格无泄漏划分与防偷看纪律",
        [
            "训练集（train_pt_index）：758 条非冗余单链 RNA / 151,220 个多尺度 decoy。",
            "开发验证集（val_clean, n=69）：剥离 34 条潜在泄漏重叠（val_overlap）后唯一用于选模与超参消融。",
            "独立冻结测试集（test_frozen, n=67；洁净去重 clean65, n=65）：全开发期严格封存，仅在 Phase 5 锁定主模型后一次性评测。",
            "外部跨预测器基准（foldbench_15, 15/15）：含 6 条完全未在本地出现的新发布 OOD RNA。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=12.5, body_size=10.5,
    )

    set_notes(
        s2,
        "课题起点始于一个令人困惑的现象：此前两代模型在 C3' RMSD 上看似下降了 0.2 Å，但在 FoldBench 官方 OpenStructure 默认 lDDT 上暴跌至 0.25 甚至 0.02。"
        "Phase 0 我们用 OST 双模式对比首次定量证伪：关闭立体化学过滤时 lDDT_no_stereo 仍为 0.63–0.66，开启后骤降至 0.02–0.26，88.8% 至 91.4% 的崩溃直接源自数百个共价键/键角与碰撞违例。"
        "同时我们清理了 34 条验证集重叠，冻结了无泄漏的 val_clean (69)、test_frozen (67) 与 foldbench_15 (15)，为整个课题打下坚实的科学基础。",
    )

    # ========== SLIDE 3: CORE METHODOLOGY ==========
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "ABRefine-RNA 核心方法：全原子纯 3D 几何等变网络 + 平底物理护栏", "核心方法", 3)

    add_card(
        s3, 0.55, 1.35, 5.95, 2.58,
        "1. 表示与主干：全原子 R1 + l=2 球谐 EquiformerV2（2.15M）",
        [
            "全原子图（6 Å 半径，k=24，高斯径向基 g=10）：保留全部碱基重原子与磷酸骨架，精准感知碱基堆积（base stacking）与非规范氢键。",
            "纯 3D 几何节点输入：仅使用原子类型与残基内位置编码，剔除 640 维 RNA-FM 与预测器专属 pLDDT，实现跨预测器零预处理直接推理。",
            "SO(2) 卷积 l=2 球谐等变消息传递：输出严格 SE(3) 等变三维位移向量 Δx（等变误差 1.0e-8）。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=12.2, body_size=10.3,
    )
    add_card(
        s3, 6.83, 1.35, 5.95, 2.58,
        "2. 耦合目标：Huber 向量损失 + SE(3) 不变 15 Å 局部距离损失",
        [
            "根治 V1 过冲（Phase 2）：原版 ABRefine Shift(τ=0.8) 解耦方向与 4:1 模长惩罚强迫输出 2.8 Å 步幅；改用三维耦合 huber_vec 后彻底消除过冲。",
            "新增 RNALocalDistanceLoss（15 Å 内全部重原子对）：直接对齐 OST lDDT 的 0.5/1/2/4 Å 局部距离定义，采用平滑 sqrt(d²+ε) 消除 NaN，SE(3) 不变误差 1.3e-6。",
            "20% 近天然增强（near_native_prob=0.20）：替代会剪切共价键的逐原子门控，教会模型在高质量结构上自动输出近零位移。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=12.2, body_size=10.3,
    )
    add_card(
        s3, 0.55, 4.18, 5.95, 2.68,
        "3. 核心创新：C¹ 光滑平底物理护栏（Flat-Bottom RNA-RB）",
        [
            "深度梯度审计破案（Phase 2 V2）：旧紧护栏将跨糖环非键角 C4'-C1'-N（真值 124.1°±4.2°）误设为 109.5°，在干净输入上制造 41× 虚假梯度锁死步幅。",
            "平底二次死区设计：移除假角 6 并基于 758 条晶体共识模板校准键长/键角/碱基平面刚体；在自然热涨落容差内（键长 0.025 Å、cosθ 0.05、刚体 0.05 Å、clash 2.40 Å）梯度为零。",
            "实测效果：干净输入假梯度骤降 54×（0.6265→0.0117），而在 0.25 Å 畸变上惩罚暴增 83×，充当零干扰物理安全栏。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=12.2, body_size=10.3,
    )
    add_card(
        s3, 6.83, 4.18, 5.95, 2.68,
        "4. 双模式推理引擎：阻尼 2-step 纯神经 + 可选 OpenMM 短松弛",
        [
            "极速纯神经模式（2-step damped, scales=[1.0, 0.5]）：动态重建全原子邻域图，第二步减半步幅精准释放残余碰撞并抑制二次偏移，仅需 0.35 s/RNA。",
            "极致精度模式（1-step + OpenMM Amber OL3）：单步高保真神经输出接 80 步 k=50 重原子约束短弛豫（1.8–2.1 s/RNA）。",
            "协同加速效应：神经前级已清除大部分立体张力，使后续 OpenMM 耗时缩短 38%（2.89→1.78 s）、结构漂移减小 15%。",
        ],
        fill=C_BG_LIGHT, accent=C_TEAL, title_size=12.2, body_size=10.3,
    )

    set_notes(
        s3,
        "这一页浓缩了 ABRefine-RNA 的四大核心方法论创新，每一项都来自第一性原理审计而非盲目调参。"
        "第一，全原子纯 3D 几何表示与 l=2 球谐等变主干；第二，用三维耦合 Huber 搭配 15 Å 局部距离损失根治了原版 Shift(τ=0.8) 的过冲，并直接对齐 lDDT 物理定义；"
        "第三，通过梯度审计抓出了错误非键角 C4'-C1'-N 导致的 41 倍假梯度，构造了 C1 光滑平底物理护栏；第四，推理端引入阻尼 2-step 迭代和可选短松弛，形成极速与高精两条部署路线。",
    )

    # ========== SLIDE 4: PHASE 2-4 ABLATION SYNTHESIS ==========
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "五大受控消融精炼出最小完备配方，每一组件均具独立定量证据", "消融全景", 4)

    headers4 = ["消融维度", "对照实验组 (val_clean, n=69)", "OST lDDT", "lDDT_ns", "违例中位", "<2 Å ΔC3'", "核心工程与科学结论"]
    rows4 = [
        ["表示范式 (P2)", "R2 8 原子骨架+重建 + OpenMM", "0.6224", "0.6408", "0/0/0", "+0.119", "缺少碱基重原子视觉，即使加力场仍低于 Raw+OpenMM (0.6251)"],
        ["表示范式 (P2)", "R1 全原子图 + 平底 RB (V3) + OpenMM", "0.6292", "0.6442", "0/0/0", "−0.008", "全原子视觉是突破力场基线的必要条件（锁定 R1）"],
        ["物理护栏 (P3.1)", "纯 L2（无 RNA-RB，无 LocalDist）", "0.0629", "0.6167", "204/401/179", "+0.106", "无平底物理护栏立刻复现立体化学崩塌"],
        ["距离损失 (P3.1)", "Huber + Flat-RB（w_dist=0）", "0.6208", "0.6398", "0/0/1", "+0.011", "仅靠坐标+护栏会损失局部距离（lDDT_ns −0.0028, TM 降）"],
        ["等变骨干 (P3.4)", "TorchMD-Net (l=1, 2.03M, 48 samp/s)", "0.6021", "0.6430", "1/2/0", "+0.000", "速度虽快 7× 但缺 l=2 高阶角向特征，低 EqV2 −0.0113"],
        ["高精保护 (P3.5)", "逐原子 pLDDT 置信门控 (conf=0.80)", "0.5583", "0.6345", "2/5/2", "−0.001", "相邻共价原子衰减系数不同直接剪切共价键（负消融实证）"],
        ["特征选择 (P3.3)", "纯 3D 几何（去 RNA-FM & pLDDT）+ 20% NN", "0.6239", "0.6451", "0/0/1", "−0.001", "防 758 条小样本过拟合，赋予零预处理跨预测器通用能力"],
        ["推理策略 (P4.1)", "纯 3D 几何 2-step 阻尼 [1.0, 0.5] (0.35s)", "0.6308", "0.6450", "0/0/0", "+0.004", "纯神经零力场 10× 提速且大幅超越 Raw+OpenMM (0.6251)"],
        ["混合终修 (P4.3)", "纯 3D 几何 1-step + OpenMM (2.10s)", "0.6356", "0.6447", "0/0/0", "−0.001", "锁定为 Phase 5 唯一主模型，val_clean 刷新 +0.0251 纪录"],
    ]
    tbl4 = s4.shapes.add_table(len(rows4) + 1, len(headers4), Inches(0.55), Inches(1.30), Inches(12.23), Inches(5.52))
    style_table(
        tbl4.table, headers4, rows4,
        [1.35, 3.05, 0.90, 0.90, 1.15, 0.96, 3.92],
        highlight_rows={7, 8}, font_size=8.8,
    )

    set_notes(
        s4,
        "表 2 完整汇总了 Phase 2 至 Phase 4 全部五大维度的受控单因素消融。这里没有一个冗余模块："
        "去掉全原子表示（R2）打不过力场；去掉平底物理护栏立刻崩塌到 0.0629；去掉 15 Å 局部距离损失则 lDDT_no_stereo 与 TM 下降；"
        "把 l=2 EquiformerV2 降级为 l=1 TorchMD-Net 损失 0.0113 lDDT；逐原子置信度门控会剪切共价键，必须用 20% 近天然增强替代；"
        "而果断剔除 RNA-FM 与 pLDDT 后，纯 3D 几何版反而取得最高泛化并支持零预处理跨预测器推理。",
    )

    # ========== SLIDE 5: FIG 4 ROADMAP EVOLUTION ==========
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "全路线演进与四大基准一致性：从立体化学崩塌到 0/0/0 违例全面大胜", "演进全景", 5)

    add_picture_fit(s5, FIG_DIR / "Fig4_phase5_roadmap_evolution.png", 0.55, 1.26, 12.23, 4.42)

    add_card(
        s5, 0.55, 5.76, 5.95, 1.20,
        "路线图逐级跃升（Phase 0 → Phase 4）",
        [
            "中位违例总数从 1,374（Legacy-AB）与 737（Legacy-V3）一路压缩至 15 → 2 → 1 → 0/0/0 完全归零。",
            "val_clean OST 默认 lDDT 同步从 0.0042 单调跃升至 0.6308（纯神经）与 0.6356（+OpenMM）。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.5, body_size=9.8,
    )
    add_card(
        s5, 6.83, 5.76, 5.95, 1.20,
        "四大独立测试集 100% 复现验证集优势",
        [
            "主模型锁定后在 val_clean (69)、test_frozen (67)、test_clean65 (65) 与 foldbench_15 (15) 保持严格单调排序：",
            "Raw-Protenix < Raw+OpenMM < ABRefine 2-step（纯神经）< ABRefine 1-step+OpenMM，零过拟合迹象。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s5,
        "图 4 呈现了课题全周期的宏观证据链。左图 A 追踪了从 Phase 0 到 Phase 4 每一次第一性原理改进如何把立体化学违例从 1,374 个压到 0 个，并把 lDDT 推到 0.636；"
        "右图 B 对比了验证集与三个完全独立冻结测试集的结果：在全部四个基准上，我们的纯神经 2-step 和 1-step+OpenMM 呈现出完全一致的阶梯式领先，彻底排除了验证集过拟合。",
    )

    # ========== SLIDE 6: FIG 1 TEST_FROZEN MAIN ==========
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "独立冻结测试集（test_frozen, n=67）：双模式均显著超越纯物理力场", "终测主结果", 6)

    add_picture_fit(s6, FIG_DIR / "Fig1_phase5_test_frozen_main.png", 0.55, 1.24, 12.23, 4.42)

    add_card(
        s6, 0.55, 5.74, 5.95, 1.24,
        "纯神经 2-step（0.35s）vs 纯物理 Raw+OpenMM（3.59s）",
        [
            "10× 速度优势且 lDDT 更高（0.6863 vs 0.6843），同时在 lDDT_ns（+0.0022, p=7.8e-5）、C3'（−0.0124 Å, p=5.6e-5）与全原子 RMSD（−0.0303 Å, p=4.2e-10, 60/67 胜）碾压纯力场。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.5, body_size=9.8,
    )
    add_card(
        s6, 6.83, 5.74, 5.95, 1.24,
        "1-step+OpenMM（2.4s）头对头配对检验全线显著胜出",
        [
            "相对 Raw-Protenix：lDDT +0.0243 (p=3.4e-10, 54/67 胜)；相对 Raw+OpenMM：lDDT +0.0056 (p=9.8e-4)、lDDT_ns +0.0019 (p=5.2e-6)、C3' −0.0093 Å (p=1.1e-4)、AA −0.0192 Å (p=9.8e-9, 59/67 胜)。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s6,
        "进入 Phase 5 核心独立冻结测试集 test_frozen (n=67)。左图 A 展示了全部 9 组模型的 OST 默认 lDDT 总榜：历史模型 Legacy-AB/V3 分别只有 0.0216 和 0.2558；"
        "TorchMD-Net 对照停在 0.6671（p=0.244 不显著）；而我们的 ABRefine-RNA 2-step 纯神经以 0.6863 超越 Raw+OpenMM（0.6843），1-step+OpenMM 更是达到 0.6899。"
        "右图 B 揭露了一个极其深刻的物理对比：纯物理力场 Raw+OpenMM 的 lDDT_no_stereo 几乎零增益（+0.0002, p=0.37 不显著）且显著恶化全原子 RMSD（+0.0038 Å, p=1.1e-4）；"
        "而 ABRefine-RNA 的两种模式在所有五项指标上全部正向且头对头显著压制 Raw+OpenMM。",
    )

    # ========== SLIDE 7: FULL TEST_FROZEN TABLE ==========
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "test_frozen (67) 与洁净子集 clean65 (65) 完整多指标与统计检验主表", "终测全表", 7)

    headers7 = ["模型（锁定权重一次评测）", "lDDT ↑ (p vs In)", "clean65 lDDT", "lDDT_ns ↑", "TM ↑", "GDT ↑", "C3' RMSD ↓", "AA RMSD ↓", "<2 Å ΔC3'", "违例均值 (c/b/a)"]
    rows7 = [
        ["Raw-Protenix (Input)", "0.6656 (—)", "0.6635", "0.6920", "0.4617", "0.5253", "11.2951", "11.3297", "0.0000", "12.5 / 0.2 / 0.2"],
        ["Legacy-AB-e06", "0.0216 (1.1e-12)", "0.0215", "0.6270", "0.4200", "0.4886", "11.0989", "11.1068", "+0.4657", "801 / 1025 / 558"],
        ["Legacy-V3-e49", "0.2558 (2.4e-12)", "0.2528", "0.6569", "0.4346", "0.5094", "11.2451", "11.2471", "+0.1717", "188 / 232 / 159"],
        ["TorchMD-Net (l=1 对照)", "0.6671 (2.4e-1 NS)", "0.6648", "0.6941", "0.4609", "0.5264", "11.2822", "11.3068", "−0.0152", "7.8 / 7.4 / 1.9"],
        ["Raw + OpenMM OL3", "0.6843 (2.2e-7)", "0.6824", "0.6922", "0.4599", "0.5258", "11.2890", "11.3334*", "−0.0632", "0.6 / 2.7 / 2.1"],
        ["ABRefine-RNA 1-step", "0.6837 (1.7e-8)", "0.6815", "0.6943", "0.4613", "0.5271", "11.2792", "11.3068", "−0.0520", "3.0 / 2.7 / 5.1"],
        ["ABRefine-RNA 2-step (纯神经)", "0.6863 (1.0e-8)", "0.6841", "0.6944", "0.4606", "0.5264", "11.2767", "11.3031", "−0.0467", "2.4 / 1.7 / 3.3"],
        ["ABRefine-Aug 2-step+OMM", "0.6885 (7.6e-9)", "0.6867", "0.6934", "0.4617", "0.5262", "11.2835", "11.3220", "−0.0623", "0.2 / 1.2 / 1.6"],
        ["RB08+Dist4 1-step+OMM", "0.6889 (4.7e-8)", "0.6871", "0.6945", "0.4611", "0.5253", "11.2873", "11.3181", "−0.0560", "0.4 / 1.1 / 1.9"],
        ["ABRefine-RNA 1-step+OMM (主)", "0.6899 (3.4e-10)", "0.6881", "0.6941", "0.4612", "0.5272", "11.2797", "11.3142", "−0.0500", "0.3 / 1.1 / 1.8"],
    ]
    tbl7 = s7.shapes.add_table(len(rows7) + 1, len(headers7), Inches(0.55), Inches(1.28), Inches(12.23), Inches(4.32))
    style_table(
        tbl7.table, headers7, rows7,
        [2.52, 1.54, 1.00, 0.88, 0.72, 0.74, 0.94, 0.96, 0.98, 1.95],
        highlight_rows={6, 9}, font_size=8.6,
    )

    banner = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.76), Inches(12.23), Inches(1.18))
    banner.fill.solid()
    banner.fill.fore_color.rgb = C_BG_BLUE
    banner.line.color.rgb = C_TEAL
    banner.line.width = Pt(1.0)
    tbb = s7.shapes.add_textbox(Inches(0.75), Inches(5.90), Inches(11.83), Inches(0.96))
    tfb = tbb.text_frame
    tfb.word_wrap = True
    r0 = tfb.paragraphs[0].add_run()
    r0.text = "关键解读（*Raw+OpenMM 全原子 RMSD 显著退化 +0.0038 Å, p=1.1e-4）："
    r0.font.name = FONT_ZH
    r0.font.size = Pt(11.0)
    r0.font.bold = True
    r0.font.color.rgb = C_NAVY
    p1 = tfb.add_paragraph()
    p1.space_before = Pt(3)
    r1 = p1.add_run()
    r1.text = "• 洁净去重子集 test_frozen_clean65 (n=65) 与全量 67 条结论完全一致（0.6635 → 0.6841 纯神经 → 0.6881 混合，超力场 +0.0057），排除任何序列冗余偏差。"
    r1.font.name = FONT_ZH
    r1.font.size = Pt(10.0)
    r1.font.color.rgb = C_DARK
    p2 = tfb.add_paragraph()
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = "• 立体化学洁净度：ABRefine-RNA 1-step+OMM 均值违例 0.3/1.1/1.8，显著低于 Raw+OpenMM 自身（0.6/2.7/2.1），证明神经前级为力场提供了更优初值盆地。"
    r2.font.name = FONT_ZH
    r2.font.size = Pt(10.0)
    r2.font.color.rgb = C_DARK

    set_notes(
        s7,
        "表 3 是论文主表草稿，汇总了 test_frozen (n=67) 与去重洁净子集 clean65 (n=65) 上全部 10 组对比的精确数值。"
        "特别提醒两个细节：一是 ABRefine-RNA 1-step+OpenMM 的平均立体化学违例（0.3/1.1/1.8）比直接对原始输入跑 OpenMM（0.6/2.7/2.1）低了一半以上，说明神经网络帮力场跨越了局部势垒；"
        "二是即使在高精度的 <2 Å 输入子集上，我们的锁定模型依然取得 −0.0500 Å 的正向 C3' RMSD 改善，完全无过拟合破坏。",
    )

    # ========== SLIDE 8: FIG 2 STRATIFIED & STEM-VS-LOOP ==========
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "细粒度生物物理剖析：长链收益最高，且柔性 Loop 环区降幅达力场 2.3×", "分层与机理", 8)

    add_picture_fit(s8, FIG_DIR / "Fig2_phase5_stratified_stem_loop.png", 0.55, 1.24, 12.23, 4.38)

    add_card(
        s8, 0.55, 5.72, 3.92, 1.26,
        "长链扩展性（>200 nt, n=19）",
        [
            "lDDT 增益高达 +0.0347 (p=1.3e-4)，大幅领先力场 (+0.0266)；C3' RMSD 降幅 −0.0119 Å 为力场 (−0.0018) 的 6.6×。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.2, body_size=9.5,
    )
    add_card(
        s8, 4.70, 5.72, 3.92, 1.26,
        "全质量区间安全正收益",
        [
            "2–5 Å、5–10 Å 与 >=10 Å 区间 C3' 降幅均为力场的 4–7×；<2 Å 高精度区间依然正向降低 0.047–0.050 Å。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=11.2, body_size=9.5,
    )
    add_card(
        s8, 8.85, 5.72, 3.93, 1.26,
        "Stem vs Loop 生物物理机理",
        [
            "配对螺旋 Stem 保持稳健（−0.005 Å）；高柔性未配对 Loop 环区 2-step 纯神经降 −0.0475 Å (p=1.2e-3)，达力场 (−0.0209) 的 2.3×！",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.2, body_size=9.5,
    )

    set_notes(
        s8,
        "图 2 从长度、输入质量和二级结构区域三个维度剖析了精修收益的物理来源。"
        "左图 A 显示在最难的 >200 nt 长链 RNA（n=19）上，ABRefine-RNA 1-step+OpenMM 带来 +0.035 lDDT 提升；"
        "中图 B 证明在中等与困难误差区间（2–5 Å, 5–10 Å, >=10 Å），我们的 C3' RMSD 改善幅度达到纯物理力场的 4 至 7 倍，同时在 <2 Å 子集仍为正改善；"
        "右图 C 的 Stem vs Loop 分层揭示了最漂亮的机理结论：Protenix 对碱基配对螺旋（Stem）的预测已相对规则，真正存在局部几何偏差的是高柔性未配对环区（Loop），"
        "而我们的模型在 Loop 区域实现了 −0.0475 Å 的坐标精修，是经典 Amber OL3 力场（−0.0209 Å）的 2.3 倍！",
    )

    # ========== SLIDE 9: FIG 3 FOLDBENCH 15 OOD ==========
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "FoldBench 15/15 跨预测器零预处理终审：6 条未见 OOD 靶标 100% 胜出", "OOD 外推验证", 9)

    add_picture_fit(s9, FIG_DIR / "Fig3_phase5_foldbench15.png", 0.55, 1.24, 12.23, 4.40)

    add_card(
        s9, 0.55, 5.74, 5.95, 1.24,
        "纯 3D 几何直读 mmCIF：彻底打破特征管线依赖",
        [
            "FoldBench 包含 6 条完全未出现在本地数据库的新发布 OOD RNA（8FB3, 8FZA, 8UTG, 8V1I, 8XZR, 9BUN）。",
            "infer_raw_cif.py 直接读取原始 mmCIF（零 RNA-FM、零 pLDDT、零 .pt），6/6 条 OOD 靶标 100% 正向提升（最高 +0.090）！",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=11.5, body_size=9.8,
    )
    add_card(
        s9, 6.83, 5.74, 5.95, 1.24,
        "统计显著性对比：纯力场不显著，ABRefine-RNA 全线显著",
        [
            "Raw+OpenMM 仅胜 7/15（p=0.076 NS）且全原子 RMSD 显著变差（+0.0086 Å, p=5.4e-3）；在 8FZA [OOD] 上反降 −0.019。",
            "ABRefine-RNA 1-step+OpenMM 达 0.6287（+0.0375, p=3.2e-3, 12/15 胜），头对头超力场 +0.0111（p=0.022）且均值违例降至 0.07/0.53/1.07。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=11.5, body_size=9.8,
    )

    set_notes(
        s9,
        "图 3 验证了模型在外部 FoldBench 全部 15 条单链 RNA 上的真实跨预测器泛化能力。因为采用了纯 3D 几何架构，我们直接用 infer_raw_cif.py 读取官方原始 mmCIF 进行端到端精修。"
        "结果非常振奋：首先，6 条红标完全未见 OOD 靶标 6 战 6 胜，例如 9BUN (+0.089)、8FB3 (+0.090 纯神经)、8UTG (+0.082)，甚至在 OpenMM 暴跌 −0.019 的 8FZA 上我们逆势提升 +0.026；"
        "其次，在整体 15 条上，Raw+OpenMM 统计不显著（p=0.076），而我们的单步纯神经（p=1.9e-3）、2-step 纯神经（p=2.2e-3）以及 1-step+OpenMM（0.6287, +0.0375, 超力场 +0.0111, p=0.022）全线显著胜出！",
    )

    # ========== SLIDE 10: CASE STUDIES & HONEST LIMITATIONS ==========
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "典型结构案例剖析：力场受阻靶标突破、OOD 大幅增益与边界诚实复盘", "案例与边界", 10)

    add_card(
        s10, 0.55, 1.35, 5.95, 2.58,
        "案例 1 — 力场完全停滞，纯神经网络强势破局（9KGG、9G4R、7WIA）",
        [
            "9KGG（267 nt 长链；test_frozen）：Raw+OpenMM 原地踏步（0.652→0.652，+0.000）；ABRefine 2-step 纯神经直接跃升至 0.736（+0.084）！",
            "9G4R（47 nt；test_frozen）：Raw+OpenMM 为 0.479（+0.000）；ABRefine 2-step 纯神经升至 0.572（+0.093）！",
            "7WIA（50 nt；FoldBench）：Raw+OpenMM 为 0.704（+0.000）；ABRefine 1-step+OMM 跃升至 0.762（+0.058），说明数据驱动 15 Å 距离先验可跳出力场局部极小值。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=12.0, body_size=10.1,
    )
    add_card(
        s10, 6.83, 1.35, 5.95, 2.58,
        "案例 2 — 力场反向恶化，ABRefine-RNA 逆势挽救（8FZA [OOD]、9E74）",
        [
            "8FZA（OOD；FoldBench）：Raw+OpenMM 在能量最小化中拉偏局部几何，lDDT 从 0.371 跌至 0.352（−0.019）；ABRefine 2-step 纯神经逆势提升至 0.397（+0.026）。",
            "9E74（255 nt 长链；test_frozen）：Raw+OpenMM 从 0.526 降至 0.511（−0.015）；ABRefine 1-step+OMM 升至 0.550（+0.024，超力场 +0.039）且 C3' RMSD 降 0.060 Å。",
            "9MQT（332 nt 超长链）：0.445 → 0.532（+0.087），验证长链高密度图上的稳健性。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=12.0, body_size=10.1,
    )
    add_card(
        s10, 0.55, 4.18, 5.95, 2.68,
        "案例 3 — FoldBench 核心靶标 8HB8 与高精 <2 Å 结构（9X6B, 9OD4）",
        [
            "8HB8（FoldBench）：输入存在大量局部立体冲突（lDDT=0.371），ABRefine 2-step 纯神经提至 0.412（+0.041），叠加短松弛达 0.454（+0.083）且 C3' RMSD 从 9.53 降至 9.49 Å。",
            "9BUN / 8FB3 / 8UTG（OOD 三连胜）：lDDT 分别提升 +0.089、+0.090（纯神经）与 +0.082，且全为 0/0/0 中位违例。",
            "高精 <2 Å 保护：201 nt 长链 9X6B（1.92 Å）稳增 0.876→0.879；9OD4（1.99 Å）C3' RMSD 直接再降 0.263 Å 至 1.73 Å。",
        ],
        fill=C_BG_AMBER, accent=C_AMBER, title_size=12.0, body_size=10.1,
    )
    add_card(
        s10, 6.83, 4.18, 5.95, 2.68,
        "案例 4 — 诚实边界与失效模式分析（7WII 与大尺度拓扑折叠）",
        [
            "7WII（FoldBench）：输入本身已相当平滑（lDDT=0.778, C3'=3.93 Å），Raw+OpenMM（0.777）与 ABRefine（0.774, −0.004）均接近平台期，无明显立体冲突可释放。",
            "大尺度全局折叠极限：当前 6 Å 局部等变精修定位为“局部几何、环区与立体化学精细修复”，单步位移控制在 ~0.2–0.5 Å，因此当输入全局折叠拓扑错误（RMSD > 20 Å）时难以产生 >5 Å 的全局重折叠（TM 保持稳定不退化）。",
            "改进方向：引入全局二级结构配对图与 SE(3) 扩散/流匹配轨迹可进一步突破全局重折叠天花板。",
        ],
        fill=C_BG_RED, accent=C_CORAL, title_size=12.0, body_size=10.1,
    )

    set_notes(
        s10,
        "为了展示物理洞察而非只报平均数，这一页选取了四组典型案例与诚实边界。"
        "左上组 9KGG、9G4R 和 7WIA 展示了纯物理力场困在局部势能极小值一动不动，而我们的纯神经模型直接把 lDDT 推高 +0.058 至 +0.093；"
        "右上组 8FZA 和 9E74 展示了力场反向掉分而 ABRefine-RNA 逆势挽救的案例；"
        "左下组验证了 FoldBench 重点靶标 8HB8（+0.083）与 <2 Å 高精长链的稳健表现；"
        "右下组诚实剖析了 7WII 的微幅持平（−0.004）以及局部精修无法改变 >20 Å 全局拓扑错误的物理边界，全部案例 CIF 文件已归档便于 PyMOL 出图。",
    )

    # ========== SLIDE 11: CONCLUSIONS, DELIVERABLES & OUTLOOK ==========
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "北极星目标全部达成：完整论文复现资产交付与下一代展望", "总结与展望", 11)

    add_card(
        s11, 0.55, 1.35, 6.10, 5.50,
        "课题北极星验收清单与已归档资产（6/6 PASS）",
        [
            "1. 立体化学与 OST 默认 lDDT：test_frozen +0.0243 (p=3.4e-10)、foldbench_15 +0.0375 (p=3.2e-3)，违例 0/0/0，显著击败 Raw+OpenMM（p=9.8e-4 / 0.022）。",
            "2. 坐标精度与环区精修：C3' 与全原子 RMSD 双双显著下降（p<=1.3e-5），Loop 环区精修幅度达 OpenMM 力场 2.3×。",
            "3. 全局与高精保护：TM-score 与 GDT-TS 稳定/正向提升；<2 Å 区间正向改善 −0.050 Å，远优于 ≤+0.020 Å 红线。",
            "4. 工程吞吐与通用性：纯神经 2-step 仅 0.35 s/RNA（10× 提速），纯 3D 几何直读任意 mmCIF，6/6 OOD 靶标全胜。",
            "5. 完整代码与权重资产：模块化 abrefine_rna/（6 项单测全过）、5 套 0/0/0 审计组会 PPTX、15 张 300-DPI 论文主图、完整 SERVER.md / RNA_ABREFINE_PLAN.md 复现台账。",
            "6. 双端一致与计算纪律：本地与 dubhe 100% 同步、Git 清晰提交推送，GPU 1/2/6/7 已于 06:43 提前 32 分钟完全清零。",
        ],
        fill=C_BG_GREEN, accent=C_GREEN, title_size=12.5, body_size=10.3,
    )
    add_card(
        s11, 6.95, 1.35, 5.83, 5.50,
        "局限性与下一代研究路线图",
        [
            "扩展 1 — 多链 RNA 与 RNA–蛋白质/小分子复合物：将平底刚体护栏与 15 Å 局部距离约束自然推广至跨链界面接触，适配 CASP16 / Boltz / AlphaFold3 复合物精修。",
            "扩展 2 — 联合全局构象重排：在局部全原子等变精修前端耦合粗粒度二级结构配对约束或 SE(3) Flow Matching，攻克 >15 Å 全局拓扑错误。",
            "扩展 3 — 全原子坐标 + 扭转角混合参数化：将核酸主链 α–ζ 与糖环伪旋转角纳入物理护栏，进一步消除单步纯神经的极少量均值键角残余违例。",
            "扩展 4 — 多预测器基准拓展：在 RhoFold+、DRfold2、NuFold 与 Boltz-1 预测输出上直接调用 infer_raw_cif.py 验证普适性，冲刺 Bioinformatics / Nature Communications 论文投稿。",
        ],
        fill=C_BG_BLUE, accent=C_NAVY, title_size=12.5, body_size=10.3,
    )

    set_notes(
        s11,
        "最后一页汇总了我们北极星目标的 6/6 全项达成情况与全部可复现资产：代码、单元测试、锁定权重路径、5 套全周期 0/0/0 审计 PPT、15 张 300-DPI 图表和完整的实验台账已全部归档并同步至 Git 仓库与服务器。"
        "右侧展望了四个最具潜力的后续方向：多链复合物扩展、耦合全局流匹配、扭转角护栏升级以及多预测器横向基准。整个 Phase 0 至 Phase 5 课题闭环圆满收官，欢迎各位老师同学批评指正！",
    )

    prs.save(str(OUT_PPT))
    print(f"Saved {OUT_PPT} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
