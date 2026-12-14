# Phase 0 组会 PPT 质量审计报告

- **目标文件**：`PPT/Phase0_20261214_组会汇报.pptx`
- **论文/汇报类型**：`methods`（问题—诊断—方案—验证主线）
- **生成状态**：已完成（16:9，10 页，4 张 300-DPI 实测证据图，10 页完整中文讲者备注）
- **脚本审计结果**（`audit_pptx_quality.py`）：
  - 初版：`high=0, medium=0, low=11`（Takeaway 文本与背景框 5.8 pt 顶边微差、Slide 9 文本框 2.9 pt 左边微差）
  - 修订后：**`high=0, medium=0, low=0`**（见 `reports/phase0/phase0_pptx_audit.md`）
- **人工自检核验项**：
  - 图表视觉核验：已人工打开检查全部 4 张 300-DPI PNG，首轮发现 Fig1 Panel a 图例与 `test_frozen` 标题重叠并已移至下方居中修复；`Å` 符号改用 `Arial Unicode MS` 首选字体后零缺字警告。
  - 标点与去模板化扫描：中文正文与标题统一使用全角中文标点，未包含任何禁止模板化套话；术语严格对齐 Terminology Ledger（`Protenix rank-1`、`v3_epoch49`、`abrefine_epoch06`、`val_clean`、`test_frozen`、`RNA-RB Loss`、`Shift Loss`、`范式 R1/R2`）。
  - 布局节奏检查：10 页依次采用封面锚点、论点引领、72/28 主图+窄栏、上下堆叠全宽图、主图+底带、全宽原生表、68/32 分层图、对比表、四阶段流程图+单测表、开放双栏计划，无机械重复卡片模板。
- **已知局限**：本地未安装 LibreOffice 无头渲染器，采用原图逐张视觉检查 + `audit_pptx_quality.py` 全量 XML 几何审计保障质量。
