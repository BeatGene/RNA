# Stage C PPTX 质量审计报告（`ppt-make`）

- **交付文件**：`PPT/StageC_20261225_H200方法升级与消融汇报.pptx`
- **论文/汇报类型**：`methods`（方法升级与严格消融叙事弧）
- **生成状态**：成功生成（9 页，16:9 宽屏，9 / 9 页含完整中文讲者备注）
- **嵌入图表（3 张，220 DPI，全部自 `reports/phase7_stageC/` 自动生成并经人工目视质检）**：
  1. `reports/phase7_stageC/figures/fig_stageC_ablation_overview.png`（Slide 4：全量消融阶梯与“几何推进 vs 违例抑制”机理诊断散点图）
  2. `reports/phase7_stageC/figures/fig_stageC_3seed_and_otcfm.png`（Slide 5：N4 PDB CCD 三随机种子复现稳定性与 N8 OT-CFM 步数扩展规律）
  3. `reports/phase7_stageC/figures/fig_stageC_paired_forest.png`（Slide 6：锁定升级版 ABRefine-RNA v2 精确配对 ΔlDDT 与 ΔAA RMSD 森林图）
- **外部原图/占位图**：无缺失或占位图；3 张数据图均完整保留坐标轴、图例、标题与误差棒。

## 自动化审计与修订闭环

- **工具**：`ppt-make/scripts/audit_pptx_quality.py`（结果保存于 `PPT/output/stageC_audit.json` 与 `PPT/output/stageC_audit_raw.md`）
- **首轮发现并修订的缺陷**：
  - 图表目视质检：首轮发现 `fig_stageC_ablation_overview.png` 右图散点标注与绿色机理注释存在轻微重叠，以及 `fig_stageC_paired_forest.png` 右图最右端统计值贴近边界；经两轮调整偏移量与坐标范围后目视确认完全无重叠、无裁切。
- **终版 XML 审计结果**：**`high = 0, medium = 0, low = 11`**（所有 `low` 项均为图像左沿或底部卡片内边距与页边距的自然对齐微差，无溢出、无重叠）。

## 专项核验（科学诚实度、标点与隐私）

- **中英文标点扫描**：中文正文、标题、表格、页脚与讲者备注中半角标点混用命中 **0 处**。
- **科学诚实度核查**：
  - 全程严守 `val_clean (n = 69)` 选模防泄漏原则，未接触 `test_frozen` 与任何外部测试集。
  - 如实披露 N5 / N6 软护栏配置下的高违例退化、N8 OT-CFM 虽低违例（23/69）但 RMSD 不及直接回归及 `Heun-4` 末步越界发散至 `0.5296`、以及锁定版 v2 在 C3′ RMSD 上略弱于历史 v1（+0.0174 vs +0.0237 Å）的真实权衡。
- **隐私脱敏核查**：全幻灯片、表格与讲者备注扫描私密节点别名、用户名、内网 IP 与私密目录路径命中 **0 处**。
