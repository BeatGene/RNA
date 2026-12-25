# Stage B PPTX 质量审计报告（`ppt-make`）

- **交付文件**：`PPT/StageB_20261225_同类RNA精修横向对比汇报.pptx`
- **论文/汇报类型**：`methods`（方法与基准横向评测叙事弧）
- **生成状态**：成功生成（10 页，16:9 宽屏，10 / 10 页含完整中文讲者备注）
- **嵌入图表（4 张，220 DPI，全部自 `reports/phase7_stageB/` 自动生成并经人工目视质检）**：
  1. `reports/phase7_stageB/figures/fig_stageB_4bench_lddt.png`（Slide 3：四大基准 × 八方法 OST 默认 lDDT 全景对比）
  2. `reports/phase7_stageB/figures/fig_stageB_paired_forest.png`（Slide 6：跨基准严格配对 ΔlDDT 95% Bootstrap CI 与 Holm 森林图）
  3. `reports/phase7_stageB/figures/fig_stageB_pareto_speed_acc.png`（Slide 7：速度–精度帕累托前沿与成功率对比）
  4. `reports/phase7_stageB/figures/fig_stageB_stereo_and_inf.png`（Slide 8：四基准立体化学违例分项占比与碱基相互作用保真度 INF_all）
- **外部原图/占位图**：无缺失或占位图；4 张自绘数据图均未裁切坐标轴、图例与标题。

## 自动化审计与修订闭环

- **工具**：`ppt-make/scripts/audit_pptx_quality.py`（结果保存于 `PPT/output/stageB_audit.json` 与 `PPT/output/stageB_audit_raw.md`）
- **首轮发现缺陷**：
  - `high`（1 项）：Slide 3 嵌入的 2×2 四宫格图按宽 12.1 英寸缩放后下沿超出 7.5 英寸版心（`shape_out_of_bounds`）。
  - `low`（3 项）：Slide 6/7/8 底部结论卡片内文本框边距微小偏差。
  - 图表目视质检（2 项）：`fig_stageB_pareto_speed_acc.png` 中 QRNAS/BRiQ 与 1-step/2-step 标注轻度重叠；`fig_stageB_paired_forest.png` 右侧末端标签略贴右界。
- **修订后复审结果**：
  - 修正 2 张图表标注位置与 x 轴边距并再次目视确认无重叠、无裁切。
  - 调整 Slide 3 图片按高度 `5.54 in` 居中排版，调整 Slide 6/7/8 图高与底部卡片间距。
  - 复跑 `audit_pptx_quality.py`：**`high = 0, medium = 0, low = 4`**（均为卡片容器与内部文本框内边距触发的良性 `alignment_near_miss`）。

## 专项核验（科学诚实度、标点与隐私）

- **中英文标点扫描**：中文正文、标题、表格、页脚与讲者备注中半角混用命中 **0 处**。
- **去模板与零夸大核查**：
  - 明确区分 `all`、`paired_success`、`screened64`、`single_chain_10` 与 `low_homology` 口径。
  - 诚实突出展示 `RNArefine (2026)` 在 `RNA-Puzzles` lDDT（0.6210）及 CASP/RNA-Puzzles `INF_all` 上的领先，以及 `RNA-BRiQ` 在 `RNA-Puzzles` C3′ RMSD（-0.48 / -0.65 Å）上的优势。
  - 对小样本（n = 8–18）多重 Holm 校正后呈 NS 的结果明确标蓝/标灰，未用名义 p < 0.05 冒充多重显著。
- **隐私脱敏核查**：扫描全部幻灯片、表格与讲者备注，私密节点别名、用户名、内网 IP 与私密目录路径命中 **0 处**。
- **已知局限**：本次验证基于 XML 结构审计 + 嵌入高分 PNG 图表逐张人工目视核查；未在本地调用 LibreOffice 渲染整页幻灯片截图，后续如需进一步微调版式可在 Keynote / PowerPoint 中快速预览。
