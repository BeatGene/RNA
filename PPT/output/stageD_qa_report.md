# Stage D PPTX 质量审计报告（`ppt-make`）

- **交付文件**：`PPT/StageD_20261225_QA门控与重排序汇报.pptx`
- **论文/汇报类型**：`methods`（方法扩展与严格收益拆解叙事弧）
- **生成状态**：成功生成（8 页，16:9 宽屏，8 / 8 页含完整中文讲者备注）
- **嵌入图表（3 张，220 DPI，全部自 `reports/phase7_stageD/` 自动生成并经人工目视质检）**：
  1. `reports/phase7_stageD/figures/fig_stageD_n1_qa_gate.png`（Slide 3：真实样本 N1 5 折交叉验证阈值扫描与零参数物理规则对比）
  2. `reports/phase7_stageD/figures/fig_stageD_n7_decomposition.png`（Slide 5：N7 三段式独立贡献拆解——lDDT / 违例与 C3′ RMSD / TM-score）
  3. `reports/phase7_stageD/figures/fig_stageD_n7_paired_forest.png`（Slide 6：N7 分段配对检验森林图）
- **外部原图/占位图**：无缺失或占位图；首轮发现 `fig_stageD_n7_decomposition.png` 右图第 3 柱上方数值与 TM 红字微重，已调整偏移并复核无重叠。

## 自动化审计与核验结果

- **XML 结构审计（`audit_pptx_quality.py`）**：**`high = 0, medium = 0, low = 13`**（所有 `low` 项均为卡片容器内边距与图片居中对齐微差，无溢出、无重叠）。
- **中英文标点扫描**：命中 **0 处**半角标点混用。
- **隐私脱敏核查**：扫描全部幻灯片、表格与讲者备注命中 **0 处**私密服务器/路径信息。
- **科学诚实度核查**：
  - N1 严格拒绝代理标签，如实报告学习型门控在低退化基率（7/69）下激进阈值反损均值的真实边界，明确不强行纳入默认管线；零参数碰撞回退规则正向收益（+0.00235）亦如实标注 `p = 0.375` NS。
  - N7 完整拆解单模型精修、纯共识重排与批量精修+重排的独立贡献，并正面披露相对单模型精修的个体切换方差（38 胜 31 负，`lDDT p = 0.161` NS）。
