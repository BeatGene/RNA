#!/usr/bin/env python3
"""Build Stage A Chinese Lab-Meeting PPTX following ppt-make skill & 2026-12-18 scientific honesty rules."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path("reports/phase7_stageA")
FIGS = ROOT / "figures"
OUT_PPT = Path("PPT/StageA_20261225_H200底座与审计复现.pptx")

# Clean academic light theme (deep slate + ocean teal + warm amber accent)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
NAVY = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
AMBER = RGBColor(0xB4, 0x53, 0x09)
RED = RGBColor(0xB9, 0x1C, 0x1C)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
SOFT_BG = RGBColor(0xF1, 0xF5, 0xF9)
TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)

FONT_CN = "PingFang SC"


def set_bg(slide, color=BG_LIGHT):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, tag: str, title: str, subtitle: str = ""):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    # Tag pill
    tb_tag = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(3.8), Inches(0.3))
    p = tb_tag.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = tag
    r.font.name = FONT_CN
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = TEAL

    # Title
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.52), Inches(12.1), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT_CN
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = NAVY

    if subtitle:
        tb_s = slide.shapes.add_textbox(Inches(0.6), Inches(1.06), Inches(12.1), Inches(0.36))
        tf_s = tb_s.text_frame
        tf_s.word_wrap = True
        p = tf_s.paragraphs[0]
        r = p.add_run()
        r.text = subtitle
        r.font.name = FONT_CN
        r.font.size = Pt(12.5)
        r.font.color.rgb = MUTED


def add_footer(slide, page_num: int, total_pages: int, source: str):
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(10.5), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = source
    r.font.name = FONT_CN
    r.font.size = Pt(9.5)
    r.font.color.rgb = MUTED

    tb_p = slide.shapes.add_textbox(Inches(11.6), Inches(7.1), Inches(1.1), Inches(0.28))
    p2 = tb_p.text_frame.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run()
    r2.text = f"{page_num} / {total_pages}"
    r2.font.name = FONT_CN
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = MUTED


def add_card(slide, x, y, w, h, fill_rgb=WHITE, border_rgb=BORDER):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.04
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = border_rgb
    sh.line.width = Pt(1.0)
    return sh


def add_bullets(slide, x, y, w, h, items: list[tuple[str, str]], font_size=13.5, space_after=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        r0 = p.add_run()
        r0.text = "▪  "
        r0.font.name = FONT_CN
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = TEAL
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_CN
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = SLATE


def add_notes(slide, text: str):
    notes = slide.notes_slide.notes_text_frame
    notes.text = text


def style_table(table, col_widths, headers, rows, font_size=10.5, highlight_rows=None):
    highlight_rows = highlight_rows or set()
    for ci, w in enumerate(col_widths):
        table.columns[ci].width = Inches(w)
    for ci, h_txt in enumerate(headers):
        cell = table.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_txt
        r.font.name = FONT_CN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for ri, row in enumerate(rows):
        is_hl = ri in highlight_rows
        bg = TEAL_BG if is_hl else (WHITE if ri % 2 == 0 else SOFT_BG)
        for ci, val in enumerate(row):
            cell = table.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_CN
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (ci == 0)
            r.font.color.rgb = TEAL if (is_hl and ci == 0) else NAVY


def main():
    sums = {d["method"]: d for d in json.loads((ROOT / "stageA_all_summaries.json").read_text(encoding="utf-8"))}
    repro = json.loads((ROOT / "stageA_coord_repro.json").read_text(encoding="utf-8"))
    timings = json.loads((ROOT / "stageA_timings.json").read_text(encoding="utf-8"))
    with (ROOT / "stageA_paired_stats.tsv").open(encoding="utf-8", newline="") as f:
        paired = {(r["method"], r["control"], r["scope"], r["metric"]): r for r in csv.DictReader(f, delimiter="\t")}

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 9

    # ------------------------------------------------------------------
    # Slide 1: Cover (Title slide)
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.45), Inches(11.4), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "ABRefine-RNA · Phase 7 Stage A 阶段汇报"
    r.font.name = FONT_CN
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    tb2 = s1.shapes.add_textbox(Inches(0.95), Inches(2.05), Inches(11.4), Inches(1.65))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    r = p.add_run()
    r.text = "双卡 H200 隔离算力底座搭建、锁定权重独立复现与 OpenMM 根因修复验证"
    r.font.name = FONT_CN
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE

    tb3 = s1.shapes.add_textbox(Inches(0.95), Inches(3.9), Inches(10.8), Inches(0.9))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    r = p.add_run()
    r.text = "严格沿用 2026-12-18 审计后的 .pt 残基编号口径、立体化学违例分项披露与精确配对统计，关闭权重复推、OpenMM 模板错误与端到端计时三项审计待办。"
    r.font.name = FONT_CN
    r.font.size = Pt(15.5)
    r.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    # Bottom 3 KPI chips on cover
    kpis = [
        ("21 / 21", "隔离容器全量单元测试通过"),
        ("0.0066 Å", "锁定 EP 06 权重 H200 重推平均原子差"),
        ("67 / 67", "OpenMM v2 修复后零模板错误/零 NaN"),
    ]
    for i, (num, desc) in enumerate(kpis):
        x = 0.95 + i * 3.8
        card = add_card(s1, x, 5.25, 3.5, 1.25, fill_rgb=RGBColor(0x1E, 0x29, 0x3B), border_rgb=TEAL)
        t = s1.shapes.add_textbox(Inches(x + 0.22), Inches(5.4), Inches(3.1), Inches(0.55))
        p = t.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = num
        r.font.name = FONT_CN
        r.font.size = Pt(26)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
        t2 = s1.shapes.add_textbox(Inches(x + 0.22), Inches(5.98), Inches(3.1), Inches(0.4))
        p2 = t2.text_frame.paragraphs[0]
        r2 = p2.add_run()
        r2.text = desc
        r2.font.name = FONT_CN
        r2.font.size = Pt(11.5)
        r2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    tb_meta = s1.shapes.add_textbox(Inches(0.95), Inches(6.85), Inches(11.4), Inches(0.35))
    p = tb_meta.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "日期：2026-12-25　|　评价口径：OpenStructure 2.8.0（resnum_alignments=True）+ 精确双侧 Wilcoxon + Holm 校正 + 5,000 次 Bootstrap 95% CI"
    r.font.name = FONT_CN
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    add_notes(s1, "本汇报面向组会汇报 Phase 7 Stage A 阶段验收结果。全部指标严格遵循 2026-12-18 审计复核口径，不沿用旧稿已撤下的夸大结论。")

    # ------------------------------------------------------------------
    # Slide 2: Audit gaps to close in Stage A (Problem & Goal)
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "01 · 问题定位与 Stage A 目标", "承接 12-18 审计结论：先补齐可复现与力场短板，再进入横向对比",
               "四项关键审计待办决定后续 Stage B–E 的实验公信力，必须在 Stage A 全部闭环。")

    gaps = [
        ("待办 1：隔离算力底座", "在双卡 H200（仅绑定 2 张物理卡）中构建离线可复现 Docker 镜像，原数据盘以只读挂载防覆写，运行全部 21 项单元测试。", TEAL),
        ("待办 2：权重到坐标复现", "此前仅复核了已有 CIF 与 OST 缓存，尚未从锁定权重（best_ost.pt / last.pt）重新前向推理并校验坐标与重评分数一致性。", BLUE),
        ("待办 3：OpenMM 失败根因", "旧力场脚本删除链内修饰残基（AP7/CBV）造成 3 例模板错，且 CUDA 单精度 L-BFGS 存在偶发 NaN；需修复并另表独立对照。", AMBER),
        ("待办 4：统一端到端计时", "撤下旧稿“10× 加速”表述后，须在同一硬件平台上按完整 I/O、构图、计算与写出边界重新计时，明确实际效率。", RED),
    ]
    for i, (head, desc, col) in enumerate(gaps):
        col_i = i % 2
        row_i = i // 2
        x = 0.6 + col_i * 6.2
        y = 1.68 + row_i * 2.48
        add_card(s2, x, y, 5.9, 2.22, WHITE, BORDER)
        strip = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.12), Inches(2.22))
        strip.fill.solid()
        strip.fill.fore_color.rgb = col
        strip.line.fill.background()

        t = s2.shapes.add_textbox(Inches(x + 0.3), Inches(y + 0.22), Inches(5.3), Inches(0.4))
        p = t.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = head
        r.font.name = FONT_CN
        r.font.size = Pt(16)
        r.font.bold = True
        r.font.color.rgb = NAVY

        tb = s2.shapes.add_textbox(Inches(x + 0.3), Inches(y + 0.72), Inches(5.35), Inches(1.3))
        tf = tb.text_frame
        tf.word_wrap = True
        p2 = tf.paragraphs[0]
        p2.line_spacing = 1.3
        r2 = p2.add_run()
        r2.text = desc
        r2.font.name = FONT_CN
        r2.font.size = Pt(13)
        r2.font.color.rgb = SLATE

    add_footer(s2, 2, total, "来源：GEMINI_AUDIT_20261218.md 审计整改项 02、05、06、13 梳理。")
    add_notes(s2, "在开展外部方法对比和大模型消融前，必须先把审计指出的四个地基问题解决：一是容器硬件隔离与只读数据保障；二是从真实权重独立复推；三是修好 OpenMM 模板错误和 NaN 但不覆盖旧记录；四是同平台端到端计时。")

    # ------------------------------------------------------------------
    # Slide 3: Full-width Workflow / Architecture Diagram (Docker + Eval)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "02 · 隔离算力与评测架构", "离线 Docker 镜像 + 只读数据挂载 + 统一 .pt 编号评测流水线",
               "单容器统一封装 PyTorch 2.7.1、OpenStructure 2.8.0 与 OpenMM 8.4.0，确保后续全部阶段版本锁定。")

    steps = [
        ("1. 离线镜像底座", "xth_abrefine_rna:v1\nCUDA 12.6 + PyTorch 2.7.1\ne3nn 0.5.1 / PyG 2.8.1\ntorch_cluster CUDA", BLUE),
        ("2. 硬件与存储隔离", "容器严格绑定 2 张 H200\n显存各 143.8 GiB\n历史数据集与环境 :ro 只读\n仅专属目录可读写", TEAL),
        ("3. 独立复推与松弛", "锁定 best_ost.pt / last.pt\n单步与阻尼两步 (1.0, 0.5)\nOpenMM v1 原版复现\nOpenMM v2 链切分修复", AMBER),
        ("4. 审计级统一评分", "OST 2.8.0 按 .pt 编号\nlDDT / lDDT_no_stereo\nFP64 Kabsch 全原子 RMSD\n违例分项 + 精确 Wilcoxon", NAVY),
    ]
    for i, (st_t, st_b, col) in enumerate(steps):
        x = 0.6 + i * 3.1
        add_card(s3, x, 1.75, 2.8, 2.55, WHITE, col)
        hdr = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.75), Inches(2.8), Inches(0.48))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = col
        hdr.line.fill.background()
        p = hdr.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = st_t
        r.font.name = FONT_CN
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = WHITE

        tb = s3.shapes.add_textbox(Inches(x + 0.16), Inches(2.38), Inches(2.48), Inches(1.75))
        tf = tb.text_frame
        tf.word_wrap = True
        p2 = tf.paragraphs[0]
        p2.line_spacing = 1.35
        r2 = p2.add_run()
        r2.text = st_b
        r2.font.name = FONT_CN
        r2.font.size = Pt(11.8)
        r2.font.color.rgb = SLATE

        if i < 3:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.86), Inches(2.85), Inches(0.18), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    # Verification summary strip
    add_card(s3, 0.6, 4.65, 12.1, 2.15, TEAL_BG, TEAL)
    t = s3.shapes.add_textbox(Inches(0.85), Inches(4.8), Inches(11.6), Inches(0.38))
    p = t.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "环境核验实测结果（均在容器内通过自动化检验）"
    r.font.name = FONT_CN
    r.font.size = Pt(14.5)
    r.font.bold = True
    r.font.color.rgb = TEAL

    add_bullets(s3, 0.85, 5.22, 11.6, 1.45, [
        ("核心单元测试全绿：", "pytest 21 / 21 全部通过（覆盖 Kabsch、SE(3) 等变性、BF16 稳定性、N5/N6/N8 模块、INF 评测与审计评测器）。"),
        ("历史权重核验留底：", "best_ost.pt（EP 06，SHA-256 前 8 位 7f4e73df）与 last.pt（EP 10，a7c22adb）及官方划分清单已安全留底；需如实说明历史仅持久保存了 EP 06 与 EP 10 权重，未保存 EP 08 权重文件（仅有 EP 08 预测 CIF）。"),
        ("OST 口径 6 位小数吻合：", "对历史 hist_1step_openmm 重跑新评测器得 lDDT = 0.703517、违例去重 23 / 67（7/10/22），与 12-18 审计报告完全一致。"),
    ], font_size=12.2, space_after=6)

    add_footer(s3, 3, total, "来源：xth_abrefine_main 容器实测日志与 reports/phase7_stageA/stageA_all_summaries.json。")
    add_notes(s3, "该图展示了 Stage A 搭建的完整离线隔离架构。重点强调两件事：第一，历史训练只保留了第 6 轮 best_ost.pt 和第 10 轮 last.pt 权重，第 8 轮只有 CIF 没有权重文件，这里如实披露；第二，我们的新 .pt 编号评测器在历史结构上复现到了小数点后六位，保证后续所有 Stage 口径零漂移。")

    # ------------------------------------------------------------------
    # Slide 4: Reproducibility evidence (Figure 1)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "03 · 锁定权重独立复现", "H200 从锁定权重重推与历史存档高度吻合，平均逐原子差 < 0.009 Å",
               "关闭 12-18 审计“尚未完成权重到坐标独立复推”的核心缺口，细微差异源于跨 GPU 架构 BF16 浮点舍入。")

    s4.shapes.add_picture(str(FIGS / "fig_stageA_repro_and_scores.png"), Inches(0.6), Inches(1.52), width=Inches(12.1))

    add_card(s4, 0.6, 5.98, 12.1, 0.98, WHITE, BORDER)
    add_bullets(s4, 0.8, 6.06, 11.7, 0.85, [
        ("坐标一致性：", f"EP 06 在 val_clean (69) 单步平均原子差 {repro['val69_ep06_1step_repro_vs_hist']['mean_of_mean_diff_a']:.4f} Å，在 test_frozen (67) 单步/两步分别为 {repro['test67_ep06_1step_repro_vs_hist']['mean_of_mean_diff_a']:.4f} Å 与 {repro['test67_ep06_2step_repro_vs_hist']['mean_of_mean_diff_a']:.4f} Å。"),
        ("分数一致性：", f"test_frozen (67) 两步重推 lDDT = {sums['repro_ep06_2step']['lddt_mean']:.6f}（历史 {sums['hist_ep06_2step']['lddt_mean']:.6f}，差 +0.00032），C3′ RMSD = {sums['repro_ep06_2step']['c3_rmsd_mean']:.5f} Å（历史 {sums['hist_ep06_2step']['c3_rmsd_mean']:.5f} Å）。"),
    ], font_size=11.8, space_after=4)

    add_footer(s4, 4, total, "来源：reports/phase7_stageA/stageA_coord_repro.json 与 stageA_all_summaries.json。")
    add_notes(s4, "左图对比了历史存档与 H200 容器独立重推在 test_frozen 67 条上的默认 lDDT；右图展示逐原子坐标差异。可以看到 EP 06 单步和两步重推的平均逐原子差仅 0.0066 到 0.0085 埃，EP 10 位移更大故跨架构 BF16 差 0.0172 埃，完全在正常数值范围，历史核心成绩可由锁定权重独立复现。")

    # ------------------------------------------------------------------
    # Slide 5: OpenMM Root-Cause Diagnosis & v2 Fix
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "04 · OpenMM 失败根因与修复设计", "完整复现旧版失败并实现链切分 + 精度阶梯修复，失败率降至 0 / 67",
               "严格保留 OpenMM v1 原始失败记录，独立建表报告 v2 修复效果与残余零位移边界案例。")

    # Left: Root cause & v2 fix box
    add_card(s5, 0.6, 1.62, 5.85, 5.25, WHITE, BORDER)
    t = s5.shapes.add_textbox(Inches(0.82), Inches(1.78), Inches(5.4), Inches(0.4))
    p = t.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "根因复现与 OpenMM v2 修复机制"
    r.font.name = FONT_CN
    r.font.size = Pt(15.5)
    r.font.bold = True
    r.font.color.rgb = NAVY

    add_bullets(s5, 0.82, 2.28, 5.4, 4.4, [
        ("H200 上实测复现 v1 失败：", "直接松弛 64 / 67 成功（9BCI、9BLM、9G4R 全部复现模板错误）；一步后松弛 62 / 67 成功（3 例模板错 + 2 例 CUDA NaN：9E74、9LEL），证实 GPU L-BFGS NaN 确系单精度随机数值发散。"),
        ("修复 1（链切分拓扑重建）：", "不再直接删除链内修饰残基（AP7/CBV）留下悬空外键，而是按标准 RNA 连续片段拆分为独立 OpenMM 链并规范 5′ 磷酸封端，保留修饰残基原坐标写回。"),
        ("修复 2（精度安全阶梯）：", "默认 CUDA mixed 精度；若能量/坐标非有限，自动依次降级 CUDA double 与 CPU double，并记录真实耗时（失败绝不记 0 秒）。"),
        ("如实披露残余边界：", "v2 虽达 67 / 67 无报错返回，但仍有 2 例（原始 9KGG/9UW0；一步后 9E75/9M79）重原子位移为 0.0 Å，说明极端局部碰撞下 80 步 L-BFGS 仅松弛了氢原子或提前停止。"),
    ], font_size=12.0, space_after=8)

    # Right: Table comparing v1 vs v2 on key audit targets
    t_r = s5.shapes.add_textbox(Inches(6.72), Inches(1.62), Inches(6.0), Inches(0.38))
    p = t_r.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "关键审计案例 v1 vs v2 逐例对比（test_frozen）"
    r.font.name = FONT_CN
    r.font.size = Pt(14.5)
    r.font.bold = True
    r.font.color.rgb = TEAL

    tbl_shape = s5.shapes.add_table(8, 6, Inches(6.72), Inches(2.08), Inches(6.0), Inches(3.35))
    style_table(
        tbl_shape.table,
        [0.75, 1.35, 0.92, 0.92, 1.03, 1.03],
        ["靶标", "旧版问题", "Raw v1", "Raw v2", "1s+v1", "1s+v2"],
        [
            ["9BCI", "链内修饰模板错", "0.8594*", "0.8596", "0.8622*", "0.8616"],
            ["9BLM", "链内修饰模板错", "0.8019*", "0.8019", "0.8113*", "0.8205"],
            ["9G4R", "链内修饰模板错", "0.4864*", "0.5637", "0.5628*", "0.5649"],
            ["9E74", "1-step GPU NaN", "0.5663", "0.5001", "0.5313*", "0.5520"],
            ["9KGG", "历史 GPU NaN", "0.7324", "0.6817†", "0.7347", "0.7290"],
            ["9EWW", "历史 1s NaN", "0.2944", "0.2944", "0.2937", "0.2938"],
            ["9G7C", "历史 1s NaN", "0.5602", "0.5744", "0.5682", "0.5682"],
        ],
        font_size=10.2,
        highlight_rows={1, 2, 3},
    )

    add_card(s5, 6.72, 5.62, 6.0, 1.25, AMBER_BG, AMBER)
    tb_n = s5.shapes.add_textbox(Inches(6.9), Inches(5.72), Inches(5.65), Inches(1.05))
    tf_n = tb_n.text_frame
    tf_n.word_wrap = True
    p = tf_n.paragraphs[0]
    p.line_spacing = 1.25
    r = p.add_run()
    r.text = "注：* 表示 v1 失败回退（与松弛前坐标完全一致）；† 表示 v2 正常返回但重原子位移 0.0 Å。可见修复 9G4R 模板错后直接松弛 lDDT 提高 +0.0773，9BLM 混合松弛提升 +0.0093 且违例归零；但 9E74/9KGG 亦提示力场精度与步数仍存在个体波动。"
    r.font.name = FONT_CN
    r.font.size = Pt(10.8)
    r.font.color.rgb = SLATE

    add_footer(s5, 5, total, "来源：reports/phase7_stageA/stageA_timings.json 与逐靶标评分表。")
    add_notes(s5, "这一页把 OpenMM 的两类历史问题拆开讲清楚：模板错误 100% 复现并已被链切分彻底解决；GPU NaN 在 v1 1-step 后也复现了 2 例，在 v2 mixed 精度下清零。但我们同样如实报告 2 个重原子零位移边界例以及 9E74/9KGG 在不同精度下的波动，绝不把 ok 状态包装成完美收敛。")

    # ------------------------------------------------------------------
    # Slide 6: Main Quantitative Results Table (test_frozen 67)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "05 · test_frozen (67) 全口径主结果表", "修复 OpenMM 全部失败后，混合方案仍以更强显著性优于纯力场",
               "统一采用 .pt 编号 OST 2.8.0 评分；同步列明全指标均值与立体化学违例靶标数。")

    t_rows = []
    order = [
        ("test_input", "Raw Input（Protenix）", "—"),
        ("openmm_v1_raw", "Raw + OpenMM v1", "64/67"),
        ("openmm_v2_raw", "Raw + OpenMM v2（修复）", "67/67"),
        ("repro_ep06_1step", "ABRefine 1-step（H200）", "67/67"),
        ("repro_ep06_2step", "ABRefine 2-step（H200）", "67/67"),
        ("openmm_v1_1step", "1-step + OpenMM v1", "62/67"),
        ("openmm_v2_1step", "1-step + OpenMM v2（修复）", "67/67"),
    ]
    for key, label, succ in order:
        d = sums[key]
        t_rows.append([
            label,
            succ,
            f"{d['lddt_mean']:.4f}",
            f"{d['lddt_no_stereo_mean']:.4f}",
            f"{d['tm_score_mean']:.4f}",
            f"{d['gdt_ts_mean']:.4f}",
            f"{d['c3_rmsd_mean']:.4f}",
            f"{d['all_atom_rmsd_mean']:.4f}",
            f"{d['viol_any_targets']}/67 ({d['viol_clashes_nz_targets']}/{d['viol_bad_bonds_nz_targets']}/{d['viol_bad_angles_nz_targets']})",
        ])

    tbl6 = s6.shapes.add_table(8, 9, Inches(0.6), Inches(1.62), Inches(12.13), Inches(3.55))
    style_table(
        tbl6.table,
        [2.5, 0.78, 0.92, 1.05, 0.92, 0.92, 1.02, 1.02, 3.0],
        ["方法（test_frozen, n=67）", "成功率", "lDDT ↑", "lDDT_ns ↑", "TM ↑", "GDT ↑", "C3′ ↓", "AA ↓", "违例去重 (Clash/Bond/Ang)"],
        t_rows,
        font_size=10.3,
        highlight_rows={6},
    )

    # Bottom takeaway strip
    add_card(s6, 0.6, 5.42, 12.13, 1.45, SOFT_BG, BORDER)
    p_hyb = paired[("openmm_v2_1step", "openmm_v2_raw", "all", "lddt")]
    p_hyb_s64 = paired[("openmm_v2_1step", "openmm_v2_raw", "screened64", "lddt")]
    p_pure = paired[("repro_ep06_2step", "openmm_v2_raw", "all", "lddt")]
    p_pure_aa = paired[("repro_ep06_2step", "openmm_v2_raw", "all", "all_atom_rmsd")]
    add_bullets(s6, 0.78, 5.52, 11.8, 1.28, [
        ("混合方案（1-step + OpenMM v2）结论稳健：",
         f"相对修复后 67/67 成功的 Raw + OpenMM v2，平均 ΔlDDT = {float(p_hyb['improvement']):+.6f}（95% CI [{float(p_hyb['ci_low']):+.4f}, {float(p_hyb['ci_high']):+.4f}]，48 胜 19 负，精确 p = {float(p_hyb['p']):.2e}，Holm6 p = {float(p_hyb['holm6']):.2e}）；在去重叠 screened64 中 ΔlDDT = {float(p_hyb_s64['improvement']):+.6f}（p = {float(p_hyb_s64['p']):.2e}）。"),
        ("纯神经两步（2-step）须保持诚实边界：",
         f"相对 Raw + OpenMM v2 的 ΔlDDT = {float(p_pure['improvement']):+.6f}（p = {float(p_pure['p']):.3f}，无统计显著差异），仅在 C3′（+0.0159 Å）与全原子 RMSD（+{float(p_pure_aa['improvement']):.4f} Å，p = {float(p_pure_aa['p']):.2e}）显著占优；立体化学违例仍高于力场（33 vs 26）。"),
    ], font_size=11.6, space_after=6)

    add_footer(s6, 6, total, "来源：reports/phase7_stageA/stageA_all_summaries.json 与 stageA_paired_stats.tsv。")
    add_notes(s6, "这张主表是最关键的实证：即便把 OpenMM 修到 67/67 全部成功，1-step + OpenMM v2 相对直接 OpenMM v2 仍有 +0.0061 lDDT、48 胜 19 负、p = 7e-6 的显著优势，且去重违例靶标数进一步降到 21/67（其中碰撞仅 5 例）。这彻底排除了“优势来自 OpenMM 失败回退”的质疑。同时我们也坦承纯神经两步的 lDDT 相对力场仍不显著、TM/GDT 不显著。")

    # ------------------------------------------------------------------
    # Slide 7: Stereochemistry & Paired Statistical Evidence (Figure 2)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "06 · 违例分项与配对显著性图谱", "分离对照对象与子集口径：清晰呈现优势边界与不显著项",
               "拒绝“0/0/0 中位数”掩盖违例，拒绝将相对 Input 的显著性混作相对力场的显著性。")

    s7.shapes.add_picture(str(FIGS / "fig_stageA_openmm_v1_vs_v2.png"), Inches(0.6), Inches(1.52), width=Inches(12.1))

    add_card(s7, 0.6, 6.02, 12.1, 0.94, WHITE, BORDER)
    add_bullets(s7, 0.8, 6.1, 11.7, 0.8, [
        ("立体化学协同效应：", "纯神经将冲突靶标从 39 降至 26，但引入了 19–29 例键长/键角偏差；叠加 OpenMM v2 后，三类违例同步压至最低（碰撞 5、键长 6、键角 21，去重 21 / 67），优于单独力场（26 / 67）。"),
        ("全局拓扑瓶颈尚未突破：", "所有方案的 TM-score 与 GDT-TS 相对输入或力场均未达统计显著（p > 0.05），且平均 RMSD 降幅 < 0.031 Å，属于局部精细修补而非大尺度重折叠。"),
    ], font_size=11.6, space_after=4)

    add_footer(s7, 7, total, "来源：reports/phase7_stageA/figures/fig_stageA_openmm_v1_vs_v2.png。")
    add_notes(s7, "左图严格按 12-18 审计规范展示了去重违例靶标数和三类非零违例数；右图将相对 Input 与相对 OpenMM v1/v2、全集与成功子集、以及 screened64 全部画在同一森林图上，绿色为 Holm 校正后显著，灰色为不显著，一目了然。")

    # ------------------------------------------------------------------
    # Slide 8: Unified Same-Platform End-to-End Timing (Figure 3)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "07 · 统一口径端到端耗时复测", "同卡 H200 实测：纯神经两步 0.283 s/RNA，混合方案反快于纯力场",
               "完整计入数据读取、构图、GPU 前向/力场最小化与 CIF 写出，彻底纠正历史跨口径计时偏差。")

    s8.shapes.add_picture(str(FIGS / "fig_stageA_e2e_timing.png"), Inches(0.6), Inches(1.62), width=Inches(8.6))

    # Right summary card
    add_card(s8, 9.4, 1.62, 3.3, 4.1, TEAL_BG, TEAL)
    t = s8.shapes.add_textbox(Inches(9.62), Inches(1.78), Inches(2.9), Inches(0.4))
    p = t.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "同平台实测倍率"
    r.font.name = FONT_CN
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = TEAL

    t1 = timings["test67_ep06_1step"]["mean_e2e_sec_per_rna"]
    t2 = timings["test67_ep06_2step"]["mean_e2e_sec_per_rna"]
    tom2 = timings["test67_openmm_v2_raw"]["mean_e2e_sec_all"]
    thyb = t1 + timings["test67_openmm_v2_1step"]["mean_e2e_sec_all"]

    add_bullets(s8, 9.62, 2.28, 2.95, 3.3, [
        ("纯神经 1-step：", f"{t1:.3f} s/RNA（较 Raw+OMM v2 快 {tom2/t1:.1f}×）。"),
        ("纯神经 2-step：", f"{t2:.3f} s/RNA（较 Raw+OMM v2 快 {tom2/t2:.1f}×，但 lDDT 与力场持平）。"),
        ("1-step + OMM v2：", f"总计 {thyb:.3f} s/RNA，反而比直接 Raw+OMM v2（{tom2:.3f} s）快 {tom2/thyb:.2f}×！原因：单步神经预精修使后续力场松弛从 2.80 s 缩短至 1.55 s。"),
    ], font_size=11.8, space_after=10)

    add_card(s8, 0.6, 5.88, 12.1, 0.98, WHITE, BORDER)
    tb8 = s8.shapes.add_textbox(Inches(0.82), Inches(5.98), Inches(11.65), Inches(0.78))
    tf8 = tb8.text_frame
    tf8.word_wrap = True
    p = tf8.paragraphs[0]
    p.line_spacing = 1.25
    r = p.add_run()
    r.text = "统计口径说明：上述时间均在单张 H200 上顺序执行 test_frozen (67) 测得，包含加载与写出完整墙钟开销；不含首次模型权重冷启动加载（~1.5 s，跨样本摊销）。OpenMM v1 旧脚本失败项不再计为 0 秒，图中按 64 条成功样本均值（2.999 s）展示。"
    r.font.name = FONT_CN
    r.font.size = Pt(11.3)
    r.font.color.rgb = SLATE

    add_footer(s8, 8, total, "来源：reports/phase7_stageA/stageA_timings.json 与 fig_stageA_e2e_timing.png。")
    add_notes(s8, "这里给出一个意外但非常扎实的新发现：按统一端到端墙钟口径，1-step + OpenMM v2 混合方案总耗时 1.736 秒，不仅精度显著高于直接 OpenMM v2，而且比直接 OpenMM v2 的 2.801 秒更快 1.61 倍，因为神经单步预先消除了大量初始冲突，让 OpenMM 收敛更快。")

    # ------------------------------------------------------------------
    # Slide 9: Limitations & Next Steps (Stage B -> E)
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "08 · 当前局限与下阶段计划（Gate A → Stage B）", "Gate A 已达成：直面现有短板，正式推进外部同类精修横向对比",
               "所有结论严格限定在已验证范围内，下一步转向跨预测器公开基准与全量方法突破。")

    # Left: Honest Limitations
    add_card(s9, 0.6, 1.68, 5.85, 5.05, AMBER_BG, AMBER)
    t_l = s9.shapes.add_textbox(Inches(0.85), Inches(1.86), Inches(5.35), Inches(0.4))
    p = t_l.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "当前必须坦诚面对的四项局限"
    r.font.name = FONT_CN
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = AMBER

    add_bullets(s9, 0.85, 2.38, 5.35, 4.15, [
        ("仍局限于小尺度精修：", "平均 C3′ / 全原子 RMSD 降幅仍 < 0.031 Å，TM-score 与 GDT-TS 无显著变化，需靠 Stage C 的层级双尺度图（N5）与碱基配对/堆叠先验（N6）突破。"),
        ("缺少真实外部横向对比：", "目前仅对比了自身输入与 OpenMM，尚未在 RNA-Puzzles、CASP15/16 等跨预测器基准上与 QRNAS、RNA-BRiQ、RNArefine（2026）头对头实测。"),
        ("单一种子与历史权重缺口：", "当前锁定权重来自单次 seed=42 训练且缺少 EP 08 持久化权重；需在 Stage C 完成 3 随机种子复训（mean ± std）与 PDB CCD 标准模板替换验证。"),
        ("OpenMM 零位移残余例：", "v2 仍有 2 / 67 极难样本在 80 步 L-BFGS 下重原子位移为 0 Å，需保持逐例监控而非盲信 ok 标签。"),
    ], font_size=12.2, space_after=9)

    # Right: Immediate Stage B-E roadmap
    add_card(s9, 6.75, 1.68, 5.95, 5.05, TEAL_BG, TEAL)
    t_r = s9.shapes.add_textbox(Inches(7.0), Inches(1.86), Inches(5.45), Inches(0.4))
    p = t_r.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "下一阶段推进计划（已同步启动离线筹备）"
    r.font.name = FONT_CN
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = TEAL

    add_bullets(s9, 7.0, 2.38, 5.45, 4.15, [
        ("Stage B（紧接执行）：", "在容器内离线编译部署 QRNAS、RNA-BRiQ（450 MB 势能库已就绪）与 RNArefine（2026 Zhang Lab 独立开源包），在 test_frozen (67)、FoldBench (15)、RNA-Puzzles 与 CASP15/16-RNA（18 靶标已就绪）上做全指标同输入横向对比。"),
        ("Stage C（双卡全量训练）：", "在双卡 H200 上完成 CCD 模板复训、3 随机种子稳定性验证，以及 N5（双尺度图）、N6（碱基配对堆叠损失）、N8（OT-CFM 流匹配）全量严格消融。"),
        ("Stage D（门控与重排序）：", "基于真实精修输出（拒绝代理标签）检验 N1 无真值 QA 门控与 N7 200-Decoy 精修重排序。"),
        ("Stage E（全基准锁定终审）：", "合入新模型至全部 4 大公开/内部基准总表，输出论文级客观资产与终期组会汇报。"),
    ], font_size=12.2, space_after=9)

    add_footer(s9, 9, total, "Gate A 状态：通过（21/21 单测、权重独立复推、OpenMM v2 67/67、统一计时与统计检验全部闭环）。")
    add_notes(s9, "总结 Stage A：底座、复现、OpenMM 修复和统一计时全部闭环。我们已经同步完成了 Stage B 所需的 QRNAS、RNA-BRiQ 势能库、RNArefine 开源包和 CASP15/16 数据下载，接下来立刻进入 Stage B 真实头对头横向对比。")

    OUT_PPT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPT))
    print(f"Saved Stage A PPTX -> {OUT_PPT} ({total} slides)")


if __name__ == "__main__":
    main()
