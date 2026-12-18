# PPTX Quality Audit

- File: `PPT/ABRefine_RNA_实验复核与组会汇报_20261218.pptx`
- Slides: 14
- Embedded media: 0
- Notes slides: 14
- Findings: high=0, medium=0, low=0

## Findings

No structural findings detected by the XML audit.

## Scope

This XML audit checks structural risk signals. It does not verify scientific correctness or replace rendered-slide visual inspection.

## 2026-12-18 按已知残基编号重评后的修订

更新第 1–6、8、12–14 页和相应备注。保留 FoldBench 与 QRNAS 各自的历史评测范围。主模型测试结构来自原第 6 轮，未推理第 8 轮。数据源为 [逐组重评](../../reports/h20_audit/rescore/README.md)。表格与图均为可编辑的原生对象，没有外部图像或公式截图。

- 初稿和终稿 XML 审计均未发现高、中、低等级结构问题。人工复核时发现第 8 页对照对象与第 13 页数据来源可能混淆，已明确为相对直接 OpenMM 的 lDDT 差和输入 .pt 记录。第 4、12 页缩短副标题，第 2 页名次改为从综合分动态计算。
- 用 python-pptx 重开 14 页并检查备注。以 STHeiti Light 重建版面预览，逐页检查图表和文本。406 个文本项及表格单元格估计宽度最大为可用宽度的 88.9%。本次未验证 PowerPoint 的原生字体渲染。

|统一用语|含义|区分|
|---|---|---|
|纯神经两步|主模型连续精修两次|旧 AB 是另一组模型|
|混合方案|神经一步加 OpenMM|直接 OpenMM 从输入开始松弛|
|C3′ RMSD|C3′ 原子拟合后的均方根偏差|全原子 RMSD 使用 .pt 监督的重原子另行拟合|
|双侧 p、校正 p|双侧精确符号秩检验、Holm 多重校正|第 4 页展示十项校正的结果|
