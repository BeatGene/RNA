# Phase 7 Final 组会汇报 PPT 质量审计报告

- **目标文件**：`PPT/Phase7_Final_20261225_全基准横向对比与终期总结.pptx`
- **生成脚本**：`scripts/build_stageE_final_ppt.py`
- **论文/汇报类型判定**：`paper_type: methods`（问题与审计闭环 → 全基准盲测主结果 → 机理升级与双引擎验证 → 高精度逐例与诚实局限 → 落地部署与交付清单）
- **生成状态**：SUCCESS（11 页完整中文字体 PPTX，全部 11 页均含详实中文讲者备注）

## 1. 插入图表与目视核验
共插入 3 张由 Stage E 锁定盲测实测数据直接绘制的高清出版级图件（220 DPI，无裁剪缺失、无图例/坐标轴截断、无文字重叠）：
1. `reports/phase7_stageE/figures/fig_phase7_final_4bench_lddt.png`（Slide 3）：4 大独立基准核心去重/低同源子集 × 9 方法 OST 默认 `lDDT` 四联全景图。
2. `reports/phase7_stageE/figures/fig_phase7_final_v2_and_n7.png`（Slide 6）：左图为 4 基准相对 Input 的 `Δ全原子 RMSD`，右图为 `test_frozen (67)` 从单结构到 N7 双引擎的盲测跃升阶梯（修订轮已微调末两项 x 轴标签间距并二次目视复检通过）。
3. `reports/phase7_stageE/figures/fig_phase7_final_paired_forest.png`（Slide 7）：跨基准精确配对 `ΔlDDT` 与 `Δ全原子 RMSD` 森林图（5,000 次 Bootstrap 95% CI，深绿标 `Holm p < 0.05`，蓝色标名义显著/`Holm NS`）。

*注：全部图件均由本仓库实测结果脚本原创绘制，无外源论文 PDF 裁图，因此省略 `asset_manifest.md`。*

## 2. 程序化 XML 审计与自检修订记录
- **首轮审计**（`audit_pptx_quality.py`）：`high=0, medium=0, low=27`（Slide 3/5/7 存在若干 3.6–5.8 pt 左导轨微差）。
- **修订动作**：统一将 Slide 3/7 大图左边界及 Slide 5 三联卡片左边界严格对齐页眉导轨 `0.60 in`，同时压缩图 2 右子图底部标签文本以增大间距。
- **终轮复审**（`PPT/output/phase7_final_audit_raw.md`）：**`high=0, medium=0, low=21`**（仅余卡片外框与内部文字缩进的 2.9–7.2 pt 设计性内边距）。

## 3. 语言、标点、科学诚实与隐私扫描
- **全角中文标点扫描**（`[\u4e00-\u9fff][,.;:][\u4e00-\u9fff]`）：**0 命中**（所有页内文本、表格及讲者备注均符合中文全角标点规范）。
- **去 AI 模板化与视觉节奏核查**：11 页交替使用深色 KPI 封面、5 列阶段流程图、左图右结论卡、全宽原生 10 行主表、三联外部盲测对比卡、双联图+三卡拆解、全宽森林图、机理消融双栏表、N1/N7 左右对照卡、`<2 Å` 逐例表+四象限局限卡、三档落地卡+资产清单，避免单一版式重复。
- **科学诚实核查**：显式区分 `vs Input` 与 `vs OpenMM/同类工具`；披露 `v2+OMM` 在 `test67` 的 1 例 OpenMM 失败回退（`66/67`）、`v2 vs v1` `lDDT` 统计持平（`test67 p=0.78 NS`、`CASP -0.0014 NS`）、`RNArefine`（`RNA-Puzzles lDDT/INF #1`）与 `RNA-BRiQ`（`RNA-Puzzles C3' -0.48 Å #1`）优势、`35–60 nt <2 Å` 短链微漂移及 N1 低退化基率边界。
- **隐私脱敏扫描**：关键词扫描确认 **0 命中**（不含任何私有主机别名、账号、内网 IP 或本地私人路径）。

## 4. 已知限制与后续建议
- 本环境未额外调用 LibreOffice 逐页渲染 PNG；已通过 `python-pptx` 显式几何约束 + `audit_pptx_quality.py` 零高/中危审计 + 全部嵌入图件高分辨率目视检查确认无越界与遮挡。建议组会演示前在 PowerPoint / Keynote 中快速预览一轮字体回退（默认 `PingFang SC`）。
