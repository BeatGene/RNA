> **2026-12-18 复核更新**　[实验复核](reports/h20_audit/RESULTS.md)、[新版组会汇报](PPT/ABRefine_RNA_实验复核与组会汇报_20261218.pptx)和[运行边界](docs/H20_TASK.md)优先。下文旧排班、账号和启动命令为历史记录。当前 H20 仅限只读，不自动启动训练或松弛。

# Phase 6 Prep：H20 空窗期 3090 预研、核心代码开发与工具链建设计划

> **定位**：在主节点 `dubhe`（H20，含 `best_ost.pt` 与 15 万训练 `.pt`）暂时不可达的空窗期，充分利用 **本机已保存的 850 个真实 RNA `.cif`（`val 103` + `test_frozen 67`）** 与 **备选节点 `rtx3090`（`ssh rtx3090`，64 CPU / 4.6 TB 盘 / 最多同时使用 3–4 张 RTX 3090 24 GiB）**，提前完成下一阶段（[RNA_NEXT_STAGE_ROADMAP.md](file:///Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA/RNA_NEXT_STAGE_ROADMAP.md)）所有**不依赖 `dubhe` 权重与全量训练集**的高价值开发、评测管线与小样本 GPU 冒烟闭环，确保 H20 一旦重新开放即可 0 等待直接满速开训与终评。  
> **配套规范**：执行前请阅读 [AGENT.md](file:///Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA/AGENT.md) 与 [SERVER.md](file:///Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA/SERVER.md)。  
> **硬性纪律**：
> 1. **GPU 红线**：在 `rtx3090` 上**最多同时占用 3–4 张 RTX 3090**（至少留 2 张 0% 空卡给实验室其他人）；
> 2. **持久化存储路径**：所有远端文件统一存放在持久化用户目录 `/remote-home/tinghaoxia/True_XiaTinghao/{RNA,work,wheels}`（GPFS 盘可用 ~1.5 TB，容器重启不丢失；不留存于易失的 `/root`）；
> 3. **防泄漏红线**：`test_frozen (67)` 的 `.cif` 仅用于外部基线（如 QRNAS / INF 基线）只读建档，**严禁用于任何小样本过拟合、超参调试或 QA 规则拟合**（冒烟与开发统一仅用 `val_clean` 子集！）；
> 4. **长时自治纪律**：严格遵守 10% 额度软休眠续跑、Write-Ahead 断点记录、清理临时文件、每阶段清晰提交推送，并在全部达标后调用 `ppt-make` skill 生成阶段汇报 PPT。

---

## Step 6.0：离线装包与 `rtx3090` 运行环境铺设
**目标**：解决 `rtx3090` 节点无外网约束，在 `/opt/conda_pt2`（已预装 PyTorch 2.2.1 + CUDA、numpy 1.26.3、scipy 1.15.3、matplotlib、pyyaml）上离线补齐轻量依赖并同步代码与本地 850 个 `.cif`。

1. **离线 wheel 准备与安装**：
   - 在本机 Mac 为 Linux x86_64 + Python 3.10 下载 `abrefine_rna` 缺失的轻量依赖：`e3nn`（含 `opt_einsum_fx`、`sympy`、`mpmath`）、`biopython`、`pandas`、`pytest`（注意不要覆盖 `rtx3090` 已装好的 CUDA 版 `torch 2.2.1`！安装时使用 `--no-deps` 或先剔除 `torch*` wheel）。
   - 传至 `rtx3090:/remote-home/tinghaoxia/True_XiaTinghao/wheels/` 后执行 `/opt/conda_pt2/bin/pip install --no-index --find-links /remote-home/tinghaoxia/True_XiaTinghao/wheels ...`。
2. **代码与本地真实 `.cif` 同步**：
   - 将仓库代码、配置、`data_manifests/` 同步至 `rtx3090:/remote-home/tinghaoxia/True_XiaTinghao/RNA`；
   - 将本机 `Code_Flow_matching/evaluation/rank1_foldbench_v3e49_abe06_20261210_155348/structures/{val,test}`（共 170 PDB / 850 `.cif`）同步至 `rtx3090:/remote-home/tinghaoxia/True_XiaTinghao/work/local_cifs/`；
   - 在 `rtx3090` 单张卡上跑通已有 `abrefine_rna/tests/` 全部 6 项单元测试，验证 CUDA + EquiformerV2 前/反向正常无报错。

- **Gate 6.0**：`rtx3090` 上 `pytest abrefine_rna/tests/` 全绿，且确认 `/remote-home/tinghaoxia/True_XiaTinghao/RNA` 与本地代码 100% 同步、占卡数 ≤ 1。

---

## Step 6.1（对应 N4）：PDB CCD / CCP4 / Olson (2001) 标准刚体模板重构与对照
**目标**：彻底消除“模板仅从 120 条训练集抽样”的审稿隐患，构建学术界公认标准 RNA 刚体模板库。

1. **获取与构建标准模板**：
   - 在本机（有外网）直接从 RCSB PDB Chemical Component Dictionary（CCD 标准 CIF：`A.cif`, `C.cif`, `G.cif`, `U.cif`）与 Clowney/Gelbin/Parkinson (1996) / Olson (2001) 经典核酸标准几何构建 `abrefine_rna/templates/rna_ccd_templates.json`，结构格式与旧 `rna_ideal_templates.json` 100% 兼容（含 A/C/G/U 碱基+`C1'`、双糖环 `C3'-endo` / `C2'-endo`、5 原子跨残基磷酸四面体 `phosphate_cross`）。
2. **定量偏差审计**：
   - 编写对比脚本，计算新 CCD 模板与旧 120 条实证模板在每类刚体单元上的 Kabsch RMSD 偏差，以及在本地 170 条实验 `native.cif` 上的天然残余 RMSD 分布，生成 `reports/phase6_prep/ccd_vs_empirical_template_audit.tsv` 与对比图。
3. **代码无缝接入**：
   - 在 `RNARigidBodyLoss` 与训练脚本中新增 `--template-source {ccd,empirical}` 参数（默认 `ccd`），补充单元测试确保两种模板均可无损切换、梯度平滑无 NaN。

- **Gate 6.1**：新旧模板在碱基与磷酸刚体上偏差 `< 0.025 Å`，在 170 条 `native.cif` 上天然 RB 残差与旧模板持平或更低，审计表与单测全绿。

---

## Step 6.2（对应 N5 / N6 / N8 / N1）：下一阶段核心模型与损失模块开发 + `rtx3090` 多卡冒烟（最多 3–4 卡）
**目标**：提前把下一代最具学术突破性的 4 个核心模块写完、单测通过，并在 `rtx3090` 上用本地真实 `val_clean` 的 `(input.cif, native.cif)` 对完成 **8–12 样本过拟合闭环 + 24 GiB 显存与吞吐 Profiling**（确保 H20 一开放就能直接全量开训，0 debug 延迟）。

1. **编写本地 CIF → 精化图样本加载器**：
   - 无需依赖 `dubhe` 的 `.pt` 文件，直接从 `(input.cif, native.cif)` 动态构造纯 3D 几何全原子样本（与 `infer_raw_cif.py` 和 `train_abrefine.py` schema 100% 对齐，供空窗期 `val_clean` 小样本冒烟与未来跨预测器微调复用）。
2. **并行开发 4 个干净模块化组件**：
   - **N5（层级双尺度图骨干）**：`abrefine_rna/models/hierarchical_equiformer.py` — 在现有 `6 Å / k=24` 全原子 EquiformerV2 微观层之上，并行耦合轻量残基级 `C4'` 介观图（`15–30 Å` 空间近邻 + 序列相对距离边 + 输入构象碱基配对边），支持微观↔介观双向消息传递与 `--backbone hierarchical_equiformer` 切换；
   - **N6（显式 RNA 碱基配对 & $\pi\text{-}\pi$ 堆叠几何先验损失）**：`abrefine_rna/losses/base_interaction_loss.py` — 自动从 native 结构提取规范/非规范碱基配对（氢键供受体距 + 环平面共面角）与相邻碱基堆叠（环质心距 ~3.4–4.2 Å + 法向量平行度），以 C¹ 平底二次死区实现可微惩罚；
   - **N8（显式条件流匹配 OT-CFM）**：扩展 `ABRefineRNAModel` 支持可选时间嵌入 `t ∈ [0, 1]`（Sinusoidal + MLP 注入标量通道），在直线路径 $x_t = (1-t)x_0 + t x_1$ 上监督速度场并结合终点预测 $\hat{x}_1$ 的平底物理护栏，实现 Euler / Heun `NFE = 1, 2, 4, 8` 采样器；
   - **N1（推理端无真值 QA 打分与 Accept/Keep 门控）**：`abrefine_rna/models/qa_gate.py` — 实现两层机制：① 无真值几何/物理规则 Accept-or-Keep 门控（基于前后平底 RB 能量、键长/键角/clash 变化与预测位移分位数）；② 共享骨干轻量残基级 QA 预测头，并将残基级改动幅度/质量分写入输出 `.cif` 的 B-factor 列。
3. **3–4 卡 RTX 3090 并行严格验证**（最多占 GPU `0, 1, 2, 3`，严格留出 GPU `4, 5` 空闲）：
   - **数学与物理单测**：验证 N5/N8 严格 SE(3) 等变性（误差 `< 1e-5`）、N6 损失在 `native` vs `input` vs `distorted` 上的判别比、N1 无真值特征在本地 `val` 的 `input` vs `v3_epoch49` vs `abrefine_epoch06` 上对立体化学崩塌样本的检出率（目标 AUROC > 0.95）；
   - **真实 RNA 8 样本过拟合闭环**（严选 `val_clean` 中短/中/长链 8 条，**绝不碰 `test_frozen`**）：3 张 3090 并行分别跑 `N5 层级双尺度`、`N6 配对/堆叠先验`、`N8 显式 OT-CFM` 的小样本过拟合，并记录 **24 GiB 3090 显存峰值（验证 `max_atoms_per_batch=4000–5000` + `checkpoint_blocks` 稳不 OOM）** 与 `samp/s` 吞吐报告。

- **Gate 6.2**：4 个模块单元测试全绿；N5/N6/N8 在真实 RNA 8 样本过拟合中均实现 RMSD 大幅下降（>40%）且内部平底 RB 违例趋零、0 NaN、3090 峰值显存 `< 21 GiB`；N1 规则门控在本地退化样本（V3/旧 AB）上实现高准确率自动拦截。

---

## Step 6.3（对应 N2 & N3）：自包含 RNA INF / 交互几何评测器 + QRNAS 外部基线先跑
**目标**：补齐 RNA 领域审稿必查的交互网络指标（INF）与外部专用精化基线（QRNAS）底座，在本地已有的 `test_frozen (67)` 输入与历史基线上先产出完整基准表。

1. **自包含高精度 RNA INF & 骨架构象评测器（`abrefine_rna/evaluation/rna_interactions.py`）**：
   - 不依赖难以离线安装的闭源二进制，基于标准核酸几何准则（碱基环局部坐标系、氢键供受体几何与距离判据、相邻碱基 $\pi\text{-}\pi$ 重叠与面间距判据、Pseudorotation phase 糖环 pucker 及 6 主链扭角 $\alpha\text{--}\zeta$）准确计算：
     - `INF_WC`（规范配对保真度）、`INF_NWC`（非规范配对）、`INF_STACK`（碱基堆叠）、`INF_all`；
     - 糖环 `C3'-endo / C2'-endo` 保持率、键长/键角/clash 细粒度统计（与 OpenStructure 口径交叉核验）；
   - 在 `rtx3090` 64 核 CPU 上对本地已有的 `test_frozen (67)` 的 `Raw-Protenix`、`Legacy-V3`、`Legacy-AB` 跑出首版 INF 基准表 `reports/phase6_prep/test_frozen_inf_baseline.tsv`。
2. **QRNAS 外部基线准备与预跑（纯 CPU，不占 GPU）**：
   - 在本机下载开源 `QRNAS` 源码与参数包，离线传至 `rtx3090` 编译（或本机编译），利用 `rtx3090` 的 64 核 CPU 在 `test_frozen (67)` 的 `Raw-Protenix input.cif` 上跑完 **QRNAS 精化输出与耗时统计**，并保存精化后的 `.cif` 与自包含 INF/RMSD/几何评估报告（等 H20 开放后只需一键过 OST 2.8.0 并合入主表！）。
   - 若 QRNAS 编译遇到不可控系统库缺失，则记录清晰排查日志，改用等价离线可编译核酸力场/脚本方案或在 H20 阶段补齐，不阻塞整体进度。

- **Gate 6.3**：自包含 INF 评测器单元测试通过且在 `test_frozen (67)` 上产出完整基准表；QRNAS（若成功编译）在 `test_frozen (67)` 上完成精化并归档结果与耗时。

---

## Step 6.4（对应 N9 + H20 回归零延迟衔接）：独立 CLI 工具链、演示界面与 H20 一键启动包
**目标**：提前完成专业学位开题承诺的工程化工具链，并为 H20 权限回归做好“10 分钟即复工”的一键衔接脚本。

1. **标准 Python CLI 封装**：
   - 新增 `pyproject.toml` 与入口命令 `abrefine-rna`（子命令：`refine`、`eval-inf`、`qa-check`、`export-report`），支持输入单个 `.cif` 或目录、指定 `--mode fast|accurate`、自动写出带 B-factor 质量/位移着色的 `.cif` 与 JSON/Markdown 体检报告，并编写完整 `README_CLI.md` 使用文档与冒烟测试。
2. **升级本地 3D 可视化演示界面**：
   - 基于现有 `Code_Flow_matching/viewer/`，增加对本地 850 个 `.cif` 及新 QA/INF 报告的加载展示支持（精修前后叠加对比、按 B-factor 高亮位移/违例区），满足后期答辩演示需求。
3. **H20 回归一键衔接脚本（`scripts/h20_resume_kit/`）**：
   - `01_backup_critical_from_dubhe.sh`：H20 一通，立即把 `best_ost.pt`（~25 MB）及 `test_frozen` / `foldbench_15` 精化 `.cif` 永久备份回本地；
   - `02_run_routeA_paper_sprint.sh`：一键在 H20 上启动路线 A 冲刺（`ABRefine-RNA` 跑 N2 INF + 3 种子复训 + N4 CCD 复训 + N3 QRNAS OST 合表 + N1 QA 拟合）；
   - `03_run_routeB_innovations.sh`：一键在 H20 上启动 N5（层级双尺度图）、N6（配对/堆叠先验）、N8（OT-CFM）与 N7（200 decoys 重排序）全量训练消融。

- **Gate 6.4**：`abrefine-rna` CLI 端到端测试通过；H20 一键衔接脚本完成语法与 dry-run 校验。

---

## Step 6.5：成果汇总、阶段组会 PPT 与 Git 归档
1. 清理 `rtx3090` 与本地全部临时文件，确认 `rtx3090` 所有 GPU 占用归零（`0 MiB / 0%`），确保本地与 `rtx3090:/remote-home/tinghaoxia/True_XiaTinghao/RNA` 代码一致。
2. 读取并严格遵循 `ppt-make` skill（`/Users/fudanxth/.gemini/config/skills/ppt-make/SKILL.md`），生成中文阶段汇报 **`PPT/Phase6Prep_{YYYYMMDD}_空窗期架构与工具链进展.pptx`** 并完成版面审计（`0/0/0`）。
3. 更新下方第 6 节进度台账，按主题清晰提交并推送至 `main/master`。

---

## 实时进度与断点快照（持续更新区）

### 阶段总览
| Step | 任务名称 | 状态 | 关键产出 | Gate 结论 |
|---|---|---|---|---|
| **Step 6.0** | `rtx3090` 离线装包、同步 850 `.cif` 与基线单测 | `DONE` | `/remote-home/tinghaoxia/True_XiaTinghao/{wheels,RNA,work/local_cifs}`（2026-12-16 已整体迁移至持久化目录）、纯 PyTorch 半径图回退 | **PASS**（`pytest` 全绿，单卡 CUDA 正常） |
| **Step 6.1** | N4：PDB CCD / CCP4 标准刚体模板重构与误差审计 | `DONE` | `rna_ccd_templates.json`、`build_ccd_templates.py`、`reports/phase6_prep/ccd_vs_empirical_template_audit.{tsv,json}` 与 300-DPI 图 | **PASS**（碱基/磷酸偏差 `0.0070–0.0127 Å < 0.025 Å`，170 native 上碱基与磷酸天然残差全面更低） |
| **Step 6.2** | N5/N6/N8/N1 核心模块开发 + 3–4 张 3090 并行冒烟与 Profiling | `DONE` | `cif_loader.py`、`hierarchical_equiformer.py`、`base_interaction_loss.py`、`ot_cfm.py`、`qa_gate.py`、`smoke_phase6_3090.py` 与 300-DPI 图 | **PASS**（SE(3) `<1e-5`；8 样本 `val_clean` 过拟合 N5 `-63.1%`/RB `0.087`、N6 `-75.4%`/RB `0.066`、N8 `-56.2%`/RB `0.336`，VRAM `<=11.4 GiB`，0 NaN；N1 按来源构造代理标签、两侧评分定义不同，不能代表实际退化检测。代理 AUROC `0.9773` / Legacy-AB `0.9928`） |
| **Step 6.3** | INF 评测与 QRNAS 对照 | 部分完成 | [分组表](reports/h20_audit/qrnas_by_status.tsv) | 67 次尝试共 38 条成功、10 条部分输出、19 条超时回退。成功组平均 149 秒，冲突减少，INF 与 C3′ RMSD 均未改善。 |
| **Step 6.4** | N9 `abrefine-rna` CLI 工具链 + 演示界面 + H20 一键衔接脚本 | `DONE` | `pyproject.toml`、`abrefine_rna/cli.py`、`README_CLI.md`、3D Viewer B-factor/QA/INF 升级、`scripts/h20_resume_kit/` | **PASS**（CLI 4 子命令端到端单测通过；全套 15 项单元测试全绿；H20 衔接脚本语法与 dry-run 全通过） |
| **Step 6.5** | 阶段组会 PPT（`ppt-make`）+ 清理 GPU + Git 归档 | `DONE` | `PPT/archive/20261215/Phase6Prep_20261215_空窗期架构与工具链进展.pptx`、`reports/phase6_prep/ppt_qa_report.md` | **PASS**（6 卡 3090 占卡 `0 MiB / 0%`，临时文件清空，PPTX 10 页 `0/0/0` 审计通过，Git 已推送） |

### 2026-12-16 历史交接记录
- **最后更新时间**：2026-12-16 00:55
- **当前所处阶段**：**Phase 6 Prep（Step 6.0 – Step 6.5）记录归档，QRNAS 有 29 条未完整完成，且 `rtx3090` 全部文件已迁移至持久化目录 `/remote-home/tinghaoxia/True_XiaTinghao/`**
- **当前活动节点**：`rtx3090`（`root@10.176.26.91 -p 8`，全部 6 张 RTX 3090 已归零 `0 MiB / 0%`，本地与 `/remote-home/tinghaoxia/True_XiaTinghao/RNA` 代码 100% 同步）
- **远端运行中任务**：无
- **关键工程排雷记录**：
  1. 解决无 `torch_cluster` 环境的离线兼容性：在 `abrefine_rna/data/dataset.py` 加入纯 PyTorch GPU/CPU 分块半径图回退；
  2. 通过 3090 过拟合闭环捕获并修复 `HierarchicalABRefineRNAModel` 中 `vec_gate=0` + `meso_disp_proj=0` 双重零初始化导致的介观梯度死锁，已加单测防回归；
  3. 修复 `models/__init__.py` 与 `losses/__init__.py` 间的循环导入问题，并为 `OTCFMRefiner` 引入低方差分层时间采样（Stratified $t$ + 15% $t=0$ 锚点）。
- **先前拟定的启动命令（当前借用账号禁用）**：
  1. 运行 `bash scripts/h20_resume_kit/01_backup_critical_from_dubhe.sh` 立即备份 Phase 3/4/5 核心权重与终审结构到本地；
  2. 运行 `bash scripts/h20_resume_kit/02_run_routeA_paper_sprint.sh` 补齐 3-seed、CCD 复训、全模型 INF 与 QRNAS 的 OST 2.8.0 主表；
  3. 运行 `bash scripts/h20_resume_kit/03_run_routeB_innovations.sh` 在全量 15 万 decoy 上启动 N5/N6/N8 与 N5+N6 联合消融。
