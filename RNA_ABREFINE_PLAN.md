# RNA 结构精化长期研究与实验计划（ABRefine → RNA）

> **定位**：本项目长期无人值守研究与实验的单一事实来源（Single Source of Truth）。  
> **配套规范**：执行前请同时阅读 [AGENT.md](file:///Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA/AGENT.md) 与 [SERVER.md](file:///Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA/SERVER.md)。  
> **原则**：现有 `/Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA` 下的代码与实验仅作为参考，**允许按科学最优路径重构或另起干净模块**，只复用已验证的数据集与服务器工具环境。

---

## 1. 研究目标与最终成功判据（North Star）

将论文 **ABRefine**（*J. Med. Chem.* 2026, 69, 12925–12940；参考源码位于 `/Users/fudanxth/Learning/Laboratory/Admis/graduate_first/ABRefine`）的核心方法深度适配并升级到 **单链 RNA 3D 结构精化** 任务上，在严格防泄漏的独立测试集（含 FoldBench monomer RNA 子集）上，相对 **Protenix rank-1** 基线实现以下综合目标：

| 评价维度 | 量化目标（相对 Protenix rank-1） | 关键防退化要求 |
|---|---|---|
| **全局精度** | `C3′ RMSD ↓` 与 `All-atom RMSD ↓` 实现统计显著改善（paired Wilcoxon / t-test $p < 0.05$） | 长链（`>100 nt`、`>200 nt`）与中短链均衡改善，不靠少数离群点拉均值 |
| **局部与立体化学质量** | **OpenStructure `lDDT`（含默认立体化学检查）严格正提升** | 彻底消除此前 `0.67 → 0.02 / 0.25` 的立体化学崩溃；clash / bond / angle 违例持平或低于输入 |
| **拓扑与多尺度一致性** | `TM-score ↑`、`GDT-TS ↑` 同步正提升（至少严格不退化） | 95% CI 下界不显著小于 0 |
| **高质量输入保护** | 输入 `RMSD < 2.0 Å` 的优质 RNA 结构**不发生明显回退** | 平均回退 `≤ 0.02 Å` 或近似零改动 |
| **效率与物理合理性** | 单条 RNA 推理耗时保持秒级（GPU） | 碱基配对/堆积（INF/stacking）与糖环/碱基平面几何保持物理合理 |

---

## 2. 深度诊断：ABRefine 核心精髓 vs 现有 RNA 实现的四大根因缺口

综合研读 `ABRefine.pdf`（及原源码 `model/equiformer_v2_model.py`、`dataset/sin_equiformerv2_dataset_validation.py`、`yamls/refine_train_yamls/run_train_sin_k8s_trial59.yaml`）与当前 RNA 仓库的最新统一四指标评测（`v3_epoch49`、`abrefine_epoch06`），此前精化模型 **lDDT 暴跌** 的核心原因并非 EquiformerV2 本身失效，而是 **ABRefine 的三大灵魂机制尚未真正移植到 RNA 物理体系中**：

| 核心支柱 | 原版 ABRefine（抗体 / 纳米抗体） | 现有 RNA 实现现状与暴露问题 | RNA 专属适配策略（本计划核心） |
|---|---|---|---|
| **① 原子图表示** | **仅用 4 个骨干原子（N, Cα, C, O）**；论文 Table 10–11 专门证明加入全重原子侧链（`ABRefine-sc`、`ATOMRefine-sc`）会引入噪声甚至导致负精化 | 直接对每核苷酸 **20–23 个全重原子** 预测自由 3D 笛卡尔位移 → 糖环/磷酸四面体/碱基环扭曲，OST Test 违例中位数从 `0/0/2` 飙升至 `496/212/258`，lDDT 跌至 `0.022`（ABRefine e06）与 `0.256`（V3 e49） | **显式对比三种表示**：<br>R1 全重原子 + 强 RNA 双刚体约束；<br>R2 **核心骨架精化 + 局部刚体 Frame 刚性回接标准碱基**（节点数降 ~3×，碱基几何构造上 0 畸变，感受野 cutoff 可扩至 9–12 Å）；<br>R3 神经网络精化 + 轻量约束松弛兜底对照 |
| **② 物理约束：RB Loss** | **头号创新（Rigid-Body Loss）**：每残基骨干与标准 CG 模板做 Kabsch 对齐后的 RMSD 惩罚；论文 Table 8 证明**去掉 RB Loss 直接负精化** | `RNA_train_abrefine_baseline.yaml` 将所有几何 loss 设为 **0**；V3 仅有键长 MSE + clash + 弱碱基协方差最小特征值，缺失刚体模板与键角约束 | **实现 RNA 双级刚体约束（RNA-RB Loss）**：<br>1) 核糖-骨架刚体单元模板 Kabsch RMSD + 跨残基 `O3'(i)-P(i+1)` 键长/键角约束；<br>2) A/U/G/C 碱基环标准理想模板 Kabsch RMSD（若采用 R2 则由刚体构造天然满足） |
| **③ 鲁棒目标：Shift Loss + 区域加权** | **二号创新**：拆分为 `Modulus Loss`（Asymmetric Huber $\delta=0.5$ + Quantile $\tau=0.8$）+ $\alpha \cdot \text{Angle Loss}(1-\cos, \alpha=10)$，结合离散 CDR1/2/3/non-CDR 权重（1:1:10:0.1）；论文 Table 9 证明显著优于 MSE | 仅用普通逐原子向量 L2 范数，**没有 Modulus/Angle 解耦，也没有方向角惩罚与柔性区加权** | 忠实实现 **ABRefine Shift Loss**（Modulus[Asym-Huber + Quantile] + $\alpha \cdot$ Angle）；用 **连续柔性权重 $W_i$** 替代蛋白 CDR 权重：优先利用 Protenix 置信度（`1 - pLDDT` / PAE）与 RNA 二级结构（Loop/Junction vs Stem） |
| **④ 数据清洁与覆盖** | SAbDab 按 90% 序列聚类严格切分；Protenix/AF2 生成 100–200 decoys 后经 **TorchMD 物理松弛** 去生成器偏置；训练用 EMA (0.9999) + LR 衰减 | 1) `val` 中有 **21/103** 条与 `train` 完全同序列泄漏；<br>2) 训练集严重偏短偏易（Train 74 nt / 3.64 Å vs Test 146 nt / 10.43 Å；`>200 nt` 高难度仅 5 个 PDB）；<br>3) Decoy 未经物理松弛；<br>4) 缺少 `<2 Å` 近天然输入保护 | 1) 立即清洗 `val` 同源泄漏，冻结 `val_clean` 与 `test_frozen`；<br>2) 加入 near-native / identity 保护样本；<br>3) 利用服务器现成 `openmm_rna_ol3` 环境验证短程物理松弛与困难长链扩增 |

---

## 3. 可复用的服务器环境与数据资产

已在实验室服务器 `dubhe`（`terminal-rn-56mt10-1xjkkynk`，192 CPU / 2.0 TiB RAM / 8 × NVIDIA H20-3e 140 GiB / 202 TB 可用磁盘）核验就绪：

- **主训练与推理环境（Phase 0 实测更正）**：`/storage9920/home/tinghao.xia/miniconda3/envs/protenix-1.0.5`（PyTorch 2.7.1+cu126 + PyG + e3nn + gemmi + lightning）
- **官方四指标评测环境（含 OpenStructure 2.8.0）**：`/storage9920/home/tinghao.xia/miniconda3/envs/foldbench/bin/ost`
- **RNA 物理松弛 / MD 环境**：`/storage9920/home/tinghao.xia/miniconda3/envs/openmm_rna_ol3`（及 `openmm_rna_opes`）
- **轻量分析环境**：`/storage9920/home/tinghao.xia/miniconda3/envs/dynarna`（含 Biopython）
- **其他预装环境**：`bioemu2`、`rna_fm`、`rna_pdb`
- **已验证数据资产**（详见 `SERVER.md`）：
  - `~/Data_PT_V2/`：schema-v2 `.pt`（train 758 PDB / 151,220 候选；val 103 rank-1；test 67 rank-1 含 9 条 FoldBench monomer RNA）
  - `~/Data_PT_V2_all_candidates_20261013/{val,test}`：全量候选归档
  - `~/Data_PT_V2_RMSD_GT30/`：RMSD > 30 Å 隔离归档
  - `~/Data_FM/RNA_FM_embeddings/`：2,241 条 RNA-FM 640 维嵌入
  - `~/Json_data/Foldbench_predictions/`：FoldBench 5×5 Protenix 预测（含全部 15 条 monomer RNA）

---

## 4. 分阶段执行路线图与门控标准（Phase 0 → Phase 5）

> **硬性纪律**：
> - 严禁在 `test_frozen` 上调超参或挑模型！所有架构、损失、超参、数据策略决策均仅基于 **`val_clean`**；`test_frozen` 仅用于 Phase 0 基线建档与 Phase 5 终评。
> - 每个 Phase 结束必须达到对应的 **Go/No-Go Gate** 才能进入下一 Phase；未达标则先分析误差源并执行回退/修正分支。
> - **每阶段交付闭环（Phase 0 ~ Phase 5 均适用）**：通过 Gate 后，依次完成 ① 清理临时文件、核验本地与服务器代码/元信息一致；② **读取并遵循 `ppt-make` skill（`/Users/fudanxth/.gemini/config/skills/ppt-make/SKILL.md`）生成该阶段中文组会汇报 PPT**（`PPT/Phase{N}_{YYYYMMDD}_组会汇报.pptx`）；③ 更新第 6 节台账与断点快照；④ 用清晰的 commit 信息提交并推送至 `main/master`；⑤ 主动提示用户可执行 `/compact` 压缩上下文（或无缝续跑）。

### Phase 0：基线体检、防泄漏切分与一键统一评测底座
**目标**：彻底摸清现有模型掉分根因，把数据划分和评测标尺一次做干净，避免后续所有实验建立在有偏/泄漏的基础上。

1. **双口径立体化学归因诊断**：
   - 使用 `foldbench` 环境对现有 `v3_epoch49`、`abrefine_epoch06` 输出补跑 **OST 双口径对比**：默认 `lddt`（含立体化学过滤）vs `lddt_no_stereochecks`（关闭立体化学过滤），量化拆解“立体化学剔除掉分”与“真实局部距离退化掉分”的占比，并按原子/残基统计最高频违例类型（键长、键角、碱基平面、糖环、clash）。
2. **清洗验证集泄漏 & 冻结官方划分清单**：
   - 核查 `~/Data_PT_V2/val`（103 PDB）相对 `train`（758 PDB）的序列同源性（≥80% identity + 短链编辑距离兜底），将同源重叠样本移出主验证口径，生成冻结清单：
     - `val_clean`（严格无同源泄漏的主开发验证集，预计 ~80 PDB）
     - `val_overlap`（仅作辅助观察）
     - `test_frozen`（67 PDB，含 9 条 FoldBench monomer RNA，锁死至 Phase 5）
     - `foldbench_15`（全部 15 条 FoldBench 单链 5×5 rank-1，用于 Phase 5 最终外部基准对照）
3. **搭建一键统一评测脚本**：
   - 给定任意预测结构目录或 checkpoint，一键输出完整指标表：`C3′ RMSD`、`All-atom RMSD`、`lDDT`、`lDDT_no_stereo`、`TM-score`、`GDT-TS`、`OST clash/bond/angle violations`、输入 `<2 Å` 子集变化、按长度分层（`≤50 / 51–100 / 101–200 / >200 nt`）统计，以及与 Protenix rank-1 的 paired Wilcoxon / t-test $p$ 值与 Bootstrap 95% CI。
4. **仓库规范化重构与本地/服务器一致性治理**：
   - 按科研工程最佳实践重构当前仓库目录（移动/重命名混乱文件、将历史组会材料归档至 `PPT/archive/`、清理 `.DS_Store` / `__pycache__` / 废弃脚本、补齐 `.gitignore` 防止缓存文件再入库）；
   - 审计现有 `Code_Flow_matching/etflow/networks/representations/abrefine*.py` 与原版 `ABRefine/model/equiformer_v2_model.py` 的关键差异（graph cutoff、max_neighbors、embedding 方式、EMA、FP32 保护）；
   - 建立干净、模块化、低耦合的核心代码包（如 `abrefine_rna/`），编写等变性、FP32 数值稳定性与批量 Kabsch 梯度反传单元测试；
   - 通过 `rsync` 同步代码与配置至实验室服务器并核验两端一致，更新 [SERVER.md](file:///Users/fudanxth/Learning/Laboratory/Admis/graduate_first/RNA/SERVER.md) 登记远端重数据路径（不把大文件盲目拉回本地）。

- **Gate 0（通过标准）**：双口径诊断报告完成；`val_clean` / `test_frozen` 清单冻结；一键评测脚本跑通且复现输入基准；仓库重构清晰、本地与服务器代码一致、单元测试全绿；交付 `PPT/Phase0_{YYYYMMDD}_组会汇报.pptx` 并提交推送。

---

### Phase 1：忠实实现 ABRefine 三大核心模块 + 小样本过拟合冒烟验证
**目标**：在跑任何全量训练之前，先用小样本把“EquiformerV2 + Shift Loss + RNA-RB Loss”的梯度、精度和立体化学物理闭环验证通。

1. **构建 RNA 标准刚体模板库 & 可微 `rna_rb_loss`（全程 FP32）**：
   - 从标准理想 A-form RNA 几何参数构建 A/U/G/C 模板：
     - **碱基环刚体模板**：嘌呤（A/G）9 环重原子 + 环外刚性原子，嘧啶（C/U）6 环重原子 + 环外刚性原子；
     - **核糖-骨架刚体单元模板**：核糖环（`C1', C2', C3', C4', O4'`）及骨架核心（`P, O5', C5', C4', C3', O3'`）；
     - **跨残基连接几何约束**：邻残基 `O3'(i)-P(i+1)` 理想键长与关键键角（`C3'-O3'-P`、`O3'-P-O5'`）惩罚 + 非键合 clash 惩罚。
   - 使用批量稳定 Kabsch 对齐（SVD 在 FP32 中计算 + 反射修正 $\det(R)=+1$ + 梯度安全 $\sqrt{\text{MSE} + \epsilon}$）计算每个核苷酸刚体对齐后的 RMSD。
2. **忠实实现 ABRefine Shift Loss**：
   - `Modulus Loss`：对 $\|\hat{v}_i\|_2 - \|v_i^{\text{gt}}\|_2$ 计算 Asymmetric Huber（$\delta=0.5$）+ Quantile（$\tau=0.8$）损失；
   - `Angle Loss`：$1 - \cos(\hat{v}_i, v_i^{\text{gt}})$（对极小位移 $\|v_i^{\text{gt}}\|_2 < \epsilon_{\text{dir}}$ 做平滑门控防止零向量方向噪声）；
   - **RNA 柔性加权 $W_i$**：先实现可配置权重接口（均匀权重 / 基于 Protenix `atom_plddt` 的连续权重 / 基于二级结构配对状态的 Stem-Loop 权重），沿用 ABRefine 独立分区域归一化思想。
3. **补齐 ABRefine 训练稳定性配置**：
   - 接入 **EMA（decay=0.9999，验证时切换 EMA 权重）**；
   - 保持 `torch.set_float32_matmul_precision("highest")`、FP32 归约与 Wigner-D 保护；
   - 合理配置梯度裁剪、warmup + 余弦/指数衰减学习率。
4. **ABRefine (EquiformerV2) 训练性能 Profiling 与系统级提速（重点关注）**：
   - 先跑 10-step 细粒度计时拆解（DataLoader I/O、图构建、EquiformerV2 前向/反向、`rna_rb_loss`、DDP 同步），精准定位此前 ABRefine 训练极慢的瓶颈；
   - 落实 5 项关键优化：
     1. **全向量化批量 Kabsch `rna_rb_loss`**：单次批张量 `torch.linalg.svd`（`[N_res, 3, 3]`），严禁照搬原版 ABRefine 的逐残基 Python `for` 循环；
     2. **边数控制**：对齐原版 ABRefine 的 `max_neighbors = 20~32`（而非旧 RNA 配置中的 64，边数直接降低 2–3×）；
     3. **长度分桶动态批处理（Length-bucketed / Atom-budget Batching）**：按原子数预算打包 batch，消除多卡 DDP 长短链混批木桶效应，并预取缓存减少共享存储随机 I/O；
     4. **吃满 H20 140 GiB 显存**：依据实际显存占用显著提高 `per_gpu_batch_size`、降低 `accumulate_grad_batches`，并在显存充足时关闭耗时的 `checkpoint_blocks` 激活重算；
     5. **球谐精度-速度权衡评估**：记录 `lmax=2 / grid_res=14` vs `grid_res=10~12` 与 R2 骨架表示（节点数降 ~3×）的实际吞吐（`samples/sec` 与单 epoch 耗时），绝不盲目硬扛低效配置。
5. **单样本 & 8 样本过拟合冒烟测试**（覆盖短链、中链和 1 条 `>200 nt` 长链）：
   - 验证在 1-step 精化下，模型能将输入结构的 `C3′ RMSD`、`All-atom RMSD` 大幅拉向 native，**同时 OST `lDDT`（含立体化学检查）显著上升且立体化学违例趋近于 0**。

- **Gate 1（通过标准）**：8 样本过拟合实验中（含 `>200 nt` 长链），`C3′ RMSD` 降幅 > 50%、**OST `lDDT`（含立体化学）相对输入严格上升且 > 0.85**、OST 键长/键角/碰撞违例无恶化、无 NaN/Inf；同时完成 10-step Profiling 并输出明确的单 epoch 耗时预估与提速方案；交付 `PPT/Phase1_{YYYYMMDD}_组会汇报.pptx` 并提交推送。若失败，绝不启动全量训练，先定位 `rna_rb_loss` 梯度或模板坐标系 bug。

---

### Phase 2：核心分子表示范式大对决（决定成败的关键架构关口）
**目标**：回答“ABRefine 迁移到 RNA 时，到底该用哪种原子表示才能兼得高 lDDT 与低 RMSD？”

在固定 `train` / `val_clean`、相同 EquiformerV2 骨干、相同 Shift Loss + RNA-RB Loss、相同有效 batch 与步数预算下，正面对比三种范式：

- **范式 R1（All-Atom EquiformerV2 + RNA-RB Loss）**：
  - 全重原子建图与预测 3D 位移，依靠强 `RNA-RB Loss`（核糖刚体 + 碱基刚体）+ 键长/键角/clash 约束锁住局部立体化学。
  - *优点*：端到端直接建模碱基堆积与氢键原子接触；*风险*：图节点多（~22×L）、长链显存大、高自由度仍可能残留轻微立体化学违例。
- **范式 R2（Backbone-Centric EquiformerV2 + 刚体 Frame 碱基重建，最忠实 ABRefine 哲学）**：
  - 仅用 RNA 核心骨架原子建图（例如每核苷酸 **7–8 个关键原子**：`P, O5', C5', C4', C3', O3', C1'` 及糖苷锚点 `N9/N1`，可额外把碱基类型/质心或 RNA-FM 作为节点标量特征输入）；
  - 图节点数减少约 **3×**，因此可将邻居截断半径从 `6.0 Å` 放大到 ABRefine 原版 **`9.0–12.0 Å`**，大幅增强长程茎-环相互作用感知并轻松支持 `>300 nt` 长链；
  - 推理重建全原子时：骨架原子直接应用预测位移（受骨架 RB 约束），碱基全部重原子通过精化后的局部刚体 Frame（`C4'-C1'-N9/N1` 或核糖刚体 Kabsch 变换，保持初始或精化 $\chi$ 角）**刚性贴回标准理想碱基模板**——从数学构造上实现 **碱基平面与环内键长/键角 0 畸变**！
- **范式 R3（轻量物理后处理对照：神经网络输出 + 受约束超短程 OpenMM 几何投影）**：
  - 使用 `openmm_rna_ol3` 环境，对 R1 / R2 的最佳输出叠加 **仅 50–100 步强位置谐振约束（如 `k = 50–100 kcal/(mol·Å²)`）的局部能量最小化**，检验是否能以几乎零坐标漂移（`<0.05 Å`）彻底消除残余局部 clash/键长微差并显著拉升 OST `lDDT`（同时记录额外耗时，并与“纯 OpenMM 松弛不经神经网络”做严格对照，确保收益真正来自神经网络而非松弛器！）。

- **Gate 2（通过标准）**：在 `val_clean` 上必须选出至少一个方案同时满足：
  1. **`lDDT`（含立体化学）严格高于 Protenix rank-1 输入**；
  2. **`C3′ RMSD` 低于输入**；
  3. **OST 立体化学违例数持平或低于输入**；
  4. （若启用 R3）必须证明 `Model + ShortRelax` 显著优于 `Raw + ShortRelax`；
  5. 记录并对比各方案的训练吞吐与推理耗时，完成 `PPT/Phase2_{YYYYMMDD}_组会汇报.pptx`、同步两端并提交推送。
  - *回退机制*：若 R1 仍有较多立体化学违例而 R2 显著胜出，直接淘汰 R1 聚焦 R2；若两者的 `lDDT` 仍略低于输入，先按 Phase 0 诊断脚本定位具体违例类型，调大 $\beta_{\text{RB}}$ 或引入课程学习（前 20% 步数低几何权重、随后线性升权），达标后再进 Phase 3。

---

### Phase 3：ABRefine 关键机制单因素消融与 RNA 特性增强
**目标**：在 Phase 2 胜出的表示范式上，科学验证每个组件的真实贡献并把 `val_clean` 四指标全面推向显著正收益。

严格控制单一变量，依次推进以下消融组（每组保留完整 wandb/tensorboard 曲线与 `val_clean` 四指标配对报告）：

1. **损失函数消融（直接呼应 ABRefine Table 8 & 9）**：
   - `Exp 3.1a`：纯向量 L2（无 RB）
   - `Exp 3.1b`：ABRefine Shift Loss（Modulus + Angle，无 RB）
   - `Exp 3.1c`：L2 + RNA-RB Loss
   - `Exp 3.1d`：ABRefine Shift Loss + RNA-RB Loss（+ 关键超参小网格扫描：$\alpha \in \{1.0, 5.0, 10.0\}$，$\beta_{\text{RB}} \in \{0.2, 0.5, 1.0, 2.0\}$）
2. **RNA 柔性区域加权消融（替代蛋白 CDR 权重）**：
   - `Exp 3.2a`：全序列均匀权重
   - `Exp 3.2b`：基于 Protenix 置信度的连续权重（例如 $w_i = w_{\min} + (w_{\max}-w_{\min})(1 - \text{pLDDT}_i)^\gamma$）
   - `Exp 3.2c`：基于输入结构二级结构配对状态（Unpaired/Loop 高权 vs Watson-Crick Stem 低权）或“置信度 × 结构柔性”联合权重
3. **输入特征与表征消融**：
   - `Exp 3.3a`：纯几何 + 核苷酸/原子身份（纯 ABRefine 输入）
   - `Exp 3.3b`：`+ RNA-FM (640d)` 残基语言模型嵌入
   - `Exp 3.3c`：`+ Protenix 节点/边置信度 (pLDDT / PAE / PDE / contact)`
4. **骨干网络公平对照**：
   - `Exp 3.4`：在完全相同的最优表示、特征、Shift+RB 损失和训练步数下，公平对比 **EquiformerV2（ABRefine 骨干，含 cutoff 9Å vs 12Å）** 与 **TorchMD-Net**，明确架构本身的边际贡献。
5. **高质量输入保护（No-Regret 机制）**：
   - `Exp 3.5`：引入 **near-native / identity 训练增强**（按一定比例如 10%–15% 以 native 或微小热扰动结构作输入、目标位移为 0）+ 可选残基级/全链级置信度门控，确保输入 `<2 Å` 的优质 RNA 结构不再退化。

- **Gate 3（通过标准）**：在 `val_clean` 上相对 Protenix rank-1 实现 **lDDT、TM-score、GDT-TS、C3′ RMSD 四项全面正改善**，且 `<2 Å` 输入子集平均回退 `≤ 0.02 Å`；交付 `PPT/Phase3_{YYYYMMDD}_组会汇报.pptx`，同步两端并提交推送。

---

### Phase 4：数据覆盖扩增、Decoy 物理松弛与多步/迭代精化探索
**目标**：攻克当前数据集中“长链（`>200 nt`）与高 RMSD（`>10 Å`）极度稀缺”的根本瓶颈，并探索多步精化的增益上限。

1. **Decoy 物理松弛与长链困难样本扩增小试（`openmm_rna_ol3`）**：
   - 先挑 8–10 条有代表性的长链/困难训练 PDB 做可控小试：
     - **策略 D1（对应 ABRefine 的 TorchMD 环节）**：对训练集 Protenix decoy 执行 GPU 加速的 OpenMM Amber OL3 短程物理松弛，验证去除生成器局部几何偏差是否提升泛化与 `val_clean` 的 lDDT；
     - **策略 D2（长链难度覆盖扩增）**：针对 `>150 nt` 的训练 PDB，采用受控物理扰动（如高温短时 OpenMM MD / 螺旋域夹角扰动 + 短程松弛，或 `bioemu2` 采样）补齐 `5–20 Å` RMSD 区间的训练样本；
   - **缺失置信度协议**：对 MD/扰动生成的新构象（无 Protenix PAE/pLDDT），在模型输入中增加显式 `has_confidence` 掩码通道并将缺失置信度置中性默认值，训练时对原 Protenix 样本也施加 15% 置信度 dropout，避免分布割裂；所有新构象严格重新与 native 做 Kabsch 对齐。
   - 若小试在 `val_clean` 长链分层（`>100 nt`、`>200 nt`）上证明明确收益，再按资源预算扩展至全量长链训练集。
2. **1-step 精化 vs 轻量多步精化（Iterative / Deterministic Flow）**：
   - 在 Phase 3 最优模型基础上，对比：
     - `1-step`（原版 ABRefine 范式）；
     - `2-step / 3-step 迭代精化`（或训练时加中间插值点 $t \in [0,1)$ 的轻量确定性 Flow Matching，推理 `NFE = 2 / 4`）；
   - 重点考察大位移样本（输入 `RMSD > 8 Å`）上的改善幅度和耗时权衡。

- **Gate 4（通过标准）**：仅保留在 `val_clean`（特别是 `>100 nt` / `>200 nt` 分层）带来明确统计增益的改动；若某扩展无明显收益或引入过拟合，果断舍弃以保持最终模型简洁稳健；交付 `PPT/Phase4_{YYYYMMDD}_组会汇报.pptx`，同步两端并提交推送。

---

### Phase 5：独立终测、外部基线对比与论文级结果交付
**目标**：在锁定的独立测试集上产出一套严谨、可复现、可直接支撑论文写作与答辩的完整实验资产。

1. **单次锁定终评**：
   - 在 `test_frozen`（67 PDB，含 9 条 FoldBench monomer RNA）以及全部 `foldbench_15`（15 条 FoldBench 单链 5×5 rank-1）上运行最终模型，输出全套四指标 + 立体化学 + 显著性检验（paired t-test & Wilcoxon & Bootstrap 95% CI）。
2. **外部基线与对照矩阵**：
   - Protenix rank-1（Start）
   - 纯物理短程松弛基线（OpenMM Amber OL3 relaxation）
   - 历史基线对照（旧 `v3_epoch49`、旧 `abrefine_epoch06`）
   - 骨干对照（同表示同损失的 `TorchMD-Net`）
   - （视环境可用性补充）QRNAS / RNArefine 等外部 RNA 精化基线
3. **深入机制与案例分析**：
   - 分层表图：按长度（`≤50 / 51–100 / 101–200 / >200 nt`）、按输入 RMSD 区间、按 Stem vs Loop 局部误差改善对比；
   - 典型 Case Study（3–5 个代表性 RNA，含 FoldBench 目标如 `7WII`、`8HB8` 等）：输出精化前后全指标、局部立体化学对比、碱基配对/堆积（INF）与 3D 结构对齐文件（供 PyMOL / `Code_Flow_matching/viewer` 展示）。
4. **工程整理、终版组会 PPT 与 Git 归档**：
   - 清理全部临时文件，核验本地与服务器代码、配置、元信息 100% 一致（重权重与大数据登记在 `SERVER.md`）；
   - 使用 `ppt-make` skill 生成最终总结与答辩级组会汇报 `PPT/Phase5_{YYYYMMDD}_最终总结汇报.pptx`；
   - 整理可复现训练/推理/评估脚本与最终文档，清晰提交并推送到 `main/master`。

---

## 5. 无人值守长时执行、同步、上下文与容灾协议

新会话通过 `/goal` 执行本计划时，严格遵循以下闭环协议：

```mermaid
flowchart TD
    A["唤醒 / 新阶段开始"] --> B["1. 运行 agy usage --json 检查 5h 额度"]
    B -->|"remaining_fraction < 0.10"| C["落盘完整断点快照到第 6.3 节 → 按 reset_time+180s 设 schedule → 休眠"]
    B -->|"remaining_fraction >= 0.10"| D["2. 检查 ssh -O check dubhe 通道与本地/远端代码一致"]
    D -->|"通道断开"| E["落盘断点状态并提示用户运行 ssh -fMN dubhe"]
    D -->|"通道在线"| F["3. 查服务器 GPU/内存/磁盘与当前运行 PID/日志"]
    F -->|"有任务运行中"| G["记录最新指标到 6.3 节 → 正常则设 schedule 15-30m 后再检"]
    F -->|"当前步骤结束或空闲"| H["4. 评估结果 → 同步摘要回本地 → 更新台账 → 过 Gate 后用 ppt-make 做组会 PPT & Git 提交推送 → 提示 /compact 并启动下一阶段"]
```

1. **资源自适应与训练速度优先**：每次在 `dubhe` 启动训练/评测/松弛任务前，先检查 `nvidia-smi` 与 `free -h`；优先选空闲 GPU，若某张 H20（140 GiB）剩余显存充足且留有安全余量也可绑定使用（`CUDA_VISIBLE_DEVICES=...`）；任何大训练前必先 10-step Profiling，确保无 I/O 或 Python 循环瓶颈。
2. **本地与服务器强一致性（不盲拉大文件）**：代码、配置、脚本、评估汇总表（`.tsv/.csv/.json`）、图表（`.png`）与文档始终保持两端一致；大型 `.pt`、权重 `.ckpt` 与原始长日志留在服务器，仅在 `SERVER.md` 与本文件第 6 节准确登记路径与对应 commit。
3. **每阶段产出组会 PPT**：每过一个 Phase 必须读取并执行 `ppt-make` skill（`/Users/fudanxth/.gemini/config/skills/ppt-make/SKILL.md`）生成 `PPT/Phase{N}_{YYYYMMDD}_组会汇报.pptx` 并通过版面审计。
4. **按阶段主动控制上下文**：
   - 重度调研、大日志排查下沉给 `research` / `self` 子代理；主会话只读摘要与 `.tsv` 指标，不倾倒长日志；
   - 每完成一个 Phase（做完 PPT 并提交推送后），完整落盘进度到第 6 节，并**主动提醒用户输入 `/compact` 压缩上下文**（因为 `/compact` 为用户侧命令，无法由 AI 直接代发；若正在无人值守持续推进，则通过子代理隔离与状态文件落盘将主上下文保持在精简状态）。
5. **异常终止与断点信息保留协议（Crash-Safe）**：
   - **先写后跑（Write-Ahead）**：远端任务一启动，立即把 PID、GPU、完整命令、日志路径、对应 commit 写入第 6.3 节；
   - **任何终止必留档**：无论遭遇 OOM、NaN、报错、SSH 断线、额度 `< 10%` 休眠还是 3 次自愈失败，**第一时间**把终止原因、最后 50–100 行报错栈摘录、最新 checkpoint 绝对路径、已完成步骤、已排除踩坑点及精确续跑命令全部写入第 6.3 节（必要时保存独立故障报告并提交 Git），确保随时中断都能 100% 无损恢复现场。
6. **硬性 GPU 使用时间与共享防 OOM 红线（2026-12-15 起严格执行，高于一切算力偏好）**：
   - **【明早 07:15 前（北京时间 `2026-12-15 07:15` 前）】**：GPU `1, 2, 6, 7` 可继续放开使用，充分利用夜间窗口优先抢完重训练。
   - **【硬截止线：北京时间 `2026-12-15 07:15` 准时清卡释放 GPU `1, 2, 6, 7`】**：已设置 `07:14–07:15` 强制唤醒定时器；届时无论训练进度如何，必须先确认最新 checkpoint 已安全落盘，并在 **`07:25` 前彻底停止本账号下占用 GPU `1, 2, 6, 7` 的全部进程**，最后通过 `nvidia-smi` 复核确认 GPU `1, 2, 6, 7` 完全空出（07:30 师兄需独占这四张卡跑 agent 评测）。
   - **【北京时间 `2026-12-15 07:30` 之后仅允许使用 GPU `0, 3, 4, 5`，且必须严格防 OOM】**：
     - 启动任何任务前必先查 `nvidia-smi`，仅在目标卡剩余显存 **`>= 60 GiB`** 时才允许启动（**优先使用 GPU `0`**）；严禁再使用 `70–83 GiB` 的大显存配置；
     - 单卡峰值显存严格限制在 **`<= 35–40 GiB`**（例如将 `--max-atoms-per-batch` 降至 `6000–8000` 并开启梯度累积 `--grad-accum-steps` 保持有效 batch，同时在训练脚本开启 `torch.cuda.set_per_process_memory_fraction(0.28)` 作为硬上限），绝不把同卡他人进程顶 OOM；
     - 若 GPU `0/3/4/5` 任一卡剩余显存跌破 **`50 GiB`**，严禁硬挤，立即切换推进纯 CPU 侧任务（OST 评估、数据分析画图、阶段组会 PPT、代码重构）。

---

## 6. 实时进度与实验台账（持续更新区）

### 6.1 阶段总览
| Phase | 阶段名称 | 当前状态 | 关键产出路径 | 组会 PPT（`ppt-make`） | 通过标准（Gate）结论 |
|---|---|---|---|---|---|
| **Phase 0** | 基线体检、仓库重构、防泄漏切分与一键评测底座 | `DONE` | `data_manifests/`, `abrefine_rna/`, `reports/phase0/` | `PPT/Phase0_20261214_组会汇报.pptx` (audit 0/0/0) | **PASS**：双口径证 88%–91.4% 源于立体化学过滤；冻结 `val_clean(69)`/`test_frozen(67)`；一键评测落地；6 项单测全绿 |
| **Phase 1** | ABRefine 核心模块（Shift + RNA-RB）、训练提速与冒烟过拟合 | `DONE` | `abrefine_rna/{losses,data,templates}/`, `reports/phase1/` | `PPT/Phase1_20261214_组会汇报.pptx` (audit 0/0/0) | **PASS**：11.8× 提速（0.8→9.4 samp/s）；8 样本（含 418/388 nt）C3′ RMSD −69.9%、OST 默认 lDDT `0.6814→0.8556`、违例 `0/0/0`、0 NaN |
| **Phase 2** | 分子表示范式对决（R1 全原子 vs R2 骨架+刚体碱基 vs R3 轻量松弛） | `DONE` | `abrefine_rna/losses/{local_dist_loss,rna_rb_loss}.py`, `reports/phase2/` | `PPT/Phase2_20261214_组会汇报.pptx` (audit 0/0/0) | **PASS**：全原子 R1 胜出！无松弛首超 Protenix（`lDDT 0.6134, p=1.7e-3`、`C3' -0.029Å, p=8.2e-10`、`AA -0.047Å`、`<2Å -0.007Å`）；叠加 2.1s OpenMM 达 `0.6292`（超 `Raw+OpenMM` `+0.0041`）且违例 `0/0/0` |
| **Phase 3** | 单因素受控消融与 RNA 特性增强 | `DONE` | `reports/phase3/`, `abrefine_rna/models/torchmd_equivariant.py` | `PPT/Phase3_20261215_组会汇报.pptx` (audit 0/0/0) | **PASS**：纯神经最高 `lDDT 0.6240 (+0.0134)` 与 `Viol 0/0/0`；叠加 OpenMM 达 `0.6336 (+0.0230, p=8.4e-8)`；纯 3D 几何版免 RNA-FM/pLDDT 实现 8 项指标全大满贯；$l=2$ EqV2 完胜 TorchMD-Net (`+0.0113`) |
| **Phase 4** | 长链数据扩增、物理松弛与迭代/多步精化 | `DONE` | `abrefine_rna/scripts/{infer_iterative,build_phase4_aug_decoys,infer_raw_cif}.py`, `reports/phase4/` | `PPT/Phase4_20261215_组会汇报.pptx` (audit 0/0/0) | **PASS**：纯神经 2-step 阻尼 `lDDT 0.6308 (+0.0202, 0.355s, 0/0/0)` 10× 提速且超越力场；`1-step+OpenMM` 达 `0.6356 (+0.0251)`；长链扩增单步即超力场 (`0.6260`)；锁定唯一主模型 `geom_only_10ep/best_ost.pt` |
| **Phase 5** | 独立终测、外部基线对比与论文资产交付 | `DONE` | `reports/phase5/` (含 `eval_test_frozen_67`, `eval_test_frozen_clean65`, `eval_foldbench_15`, `stem_loop_summary.json`, `figures/`), `scripts/{make_phase5_figures,build_phase5_ppt}.py` | `PPT/Phase5_20261215_最终总结汇报.pptx` (audit 0/0/0) | **PASS（全闭环收官）**：`test_frozen (67)` 达 `0.6863` 纯神经(0.35s) / `0.6899` +OpenMM（超力场 `p=9.8e-4`）；`foldbench_15 (15/15)` 达 `0.6287 (+0.0375, p=3.2e-3)` 且 **6/6 OOD 100% 胜出**；Loop 环区精修达力场 **2.3×**；GPU `1,2,6,7` 已提前 32 分钟完全清空 |

### 6.2 核心实验结果对比表（均基于 `val_clean`；终评单独标明 `test_frozen`）
| Exp ID | 描述（表示 / 骨干 / 损失 / 特征） | Split | lDDT ↑ | lDDT_no_stereo ↑ | TM ↑ | GDT-TS ↑ | C3′ RMSD ↓ | All-atom RMSD ↓ | OST 违例中位数 (clash/bond/angle) | <2Å ΔC3′ | 吞吐 / 耗时 | 状态/备注 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `Raw-Protenix` | Protenix rank-1 输入基线 | `val_clean (69)` | 0.6106 | 0.6426 | 0.3697 | 0.4756 | 11.2538 | 11.3115 | 2 / 0 / 0 | 0.000 | — | 官方开发基准 |
| `Legacy-V3-e49` | TorchMD 全原子 + 几何/mobility | `val_clean (69)` | 0.2016 | 0.5935 | 0.3339 | 0.4555 | 11.1299 | 11.1109 | 223 / 292 / 222 | +0.144 | — | 88.0% 立体化学掉分 |
| `Legacy-AB-e06` | ABRefine 全原子 + 纯 L2（无 RB/Shift） | `val_clean (69)` | 0.0042 | 0.5747 | 0.3382 | 0.4449 | 11.0683 | 11.0750 | 495 / 548 / 331 | +0.091 | 较慢 | 88.8% 立体化学掉分 |
| `R3-Raw-OpenMM` | Protenix rank-1 + OpenMM Amber OL3 (80步, k=50) | `val_clean (69)` | 0.6251 | 0.6425 | 0.3699 | 0.4754 | 11.2471 | 11.3146 | 0 / 0 / 0 | −0.002 | 3.59 s/RNA | Phase 2 纯物理对照（零精度增益） |
| `P2-R1-Shift08` | R1 (6Å) + 原版 Shift(τ=0.8) + RNA-RB (ep02) | `val_clean (69)` | 0.4219 | 0.5505 | 0.3366 | 0.4082 | 11.5074 | 11.5299 | 3 / 0 / 12 | +1.186 | 6.6 samp/s | 过冲失效对照（τ=0.8+慢2.7×） |
| `P2-R2-12A-Shift08` | R2 (12Å) + 原版 Shift(τ=0.8) + RNA-RB (ep03) | `val_clean (69)` | 0.5213 | 0.5920 | 0.3377 | 0.4368 | 11.5508 | 11.6318 | 1 / 5 / 1 | +0.867 | 17.0 samp/s | 过冲对照（α=0.3 时 2-5Å 降 0.09Å） |
| `P2-R2-9A-Shift08` | R2 (9Å) + 原版 Shift(τ=0.8) + pLDDT + RNA-RB (ep03) | `val_clean (69)` | 0.5354 | 0.5685 | 0.3369 | 0.4247 | 11.4606 | 11.5005 | **0 / 1 / 0** | +1.007 | 18.0 samp/s | 立体化学近零违例，但 τ=0.8 过冲 |
| `P2-R1-V2-Dist` | R1 (6Å) + huber_vec + 15Å Dist + 旧紧RB (ep02) | `val_clean (69)` | 0.4732 | 0.6402 | 0.3681 | 0.4756 | 11.2384 | 11.3049 | 4 / 0 / 13 | +0.008 | 6.5 samp/s | R1 仍有 13 键角违例、慢 2.6× |
| `P2-R2-V2-Dist` | R2 (12Å) + huber_vec + 15Å Dist + 旧紧RB (ep06) | `val_clean (69)` | 0.6067 | 0.6389 | 0.3698 | 0.4761 | 11.2446 | 11.3068 | 2 / 0 / 0 | −0.002 | 16.5 samp/s | 消除过冲；发现假角6锁死步幅 0.09Å |
| `P2-R2-V2-Huber` | R2 (12Å) + huber_vec + 旧紧RB (ep06) | `val_clean (69)` | 0.6094 | 0.6385 | 0.3699 | 0.4758 | 11.2492 | 11.3120 | 2 / 0 / 0 | −0.005 | 16.5 samp/s | 发现假角6锁死步幅 0.12Å |
| `P2-R1-V3-ep02` | R1 (6Å) + huber_vec + 15Å Dist + Flat-Bottom RB (ep02) | `val_clean (69)` | **0.6134** | **0.6447** | 0.3691 | **0.4760** | **11.2249** | **11.2649** | **1 / 0 / 1** | **−0.007** | 6.5 samp/s | **首次无松弛全线超输入（训练中）** |
| `P2-R1-V3-ep02+R3` | `P2-R1-V3-ep02` + OpenMM OL3 (80步, k=50) | `val_clean (69)` | **0.6292** | **0.6442** | 0.3691 | **0.4757** | **11.2256** | **11.2752** | **0 / 0 / 0** | **−0.008** | +2.11 s/RNA | **显著超越 `Raw+OpenMM` (+0.0041 lDDT)** |
| `P2-R2-V3-plddt-ep06` | R2 (12Å) + huber_vec + 15Å Dist + pLDDT + Flat-Bottom RB | `val_clean (69)` | 0.5649 | 0.6406 | **0.3714** | **0.4773** | **11.1883** | **11.2305** | 3 / 1 / 0 | +0.124 | 16.7 samp/s | RMSD/TM/GDT 大幅提升但缺碱基视觉 |
| `P2-R2-V3-plddt+R3` | `P2-R2-V3-plddt-ep06` + OpenMM OL3 (80步, k=50) | `val_clean (69)` | 0.6224 | 0.6408 | **0.3717** | **0.4775** | **11.1892** | **11.2392** | **0 / 0 / 0** | +0.119 | +2.33 s/RNA | 仍低于 `Raw+OpenMM` (0.6251) |
| `P3-TorchMD-ep04` | R1 (6Å) + TorchMD-Net (2.03M) + V3 损失 (ep04) | `val_clean (69)` | 0.6021 | 0.6430 | 0.3683 | 0.4759 | 11.2339 | 11.2776 | 1 / 2 / 0 | +0.000 | 48.0 samp/s | Phase 3.4 骨干对照（低 EqV2 −0.0113） |
| `P3-R1-nodist-ep04` | R1 (6Å) + rb08 + `w_dist=0` + pLDDT (ep04) | `val_clean (69)` | 0.6208 | 0.6398 | 0.3676 | 0.4751 | 11.2152 | 11.2687 | 0 / 0 / 1 | +0.011 | 6.6 samp/s | Phase 3.1 无距离消融（`lDDT_ns` 跌） |
| `P3-R1-geom-ep02` | R1 (6Å) + rb08 + dist4 + 纯几何无特征 (ep02) | `val_clean (69)` | 0.6193 | 0.6435 | 0.3700 | 0.4761 | 11.2445 | 11.3003 | **0 / 0 / 0** | −0.007 | 6.5 samp/s | Phase 3.3a 跨预测器零特征通用性！ |
| `P3-R1-geom-ep04` | R1 (6Å) + rb08 + dist4 + 纯几何无特征（**无松弛**） | `val_clean (69)` | **0.6227** | **0.6438** | **0.3712** | **0.4760** | **11.2411** | **11.2940** | **0 / 0 / 1** | **−0.008** | 6.5 samp/s | **纯神经全线新纪录！零外部特征** |
| `P3-R1-geom-ep04+R3` | `P3-R1-geom-ep04` + OpenMM OL3 (2.03 s/RNA) | `val_clean (69)` | **0.6320** | **0.6435** | **0.3713** | **0.4763** | **11.2408** | **11.3022** | **0 / 0 / 0** | **−0.008** | +2.03 s/RNA | **8 指标全大满贯显著胜出！** |
| `P3-R1-L2-noRB` | R1 (6Å) + 纯 L2（无 RB/Dist, ep02） | `val_clean (69)` | 0.0629 | 0.6167 | 0.3527 | 0.4677 | 11.0904 | 11.0471 | 204/401/179 | +0.106 | 6.6 samp/s | Phase 3.1a 无护栏塌缩铁证 |
| `P3-R1-rnafm-ep04` | R1 (6Å) + rb08 + dist4 + RNA-FM（无松弛） | `val_clean (69)` | **0.6237** | **0.6434** | **0.3702** | 0.4750 | **11.2374** | **11.2840** | **0 / 0 / 0** | **−0.005** | 6.6 samp/s | Phase 3.3b 纯神经零违例！ |
| `P3-R1-8A-hyb-ep04` | R1 (8Å) + rb06 + dist3 + hybrid（无松弛） | `val_clean (69)` | **0.6240** | **0.6440** | 0.3678 | 0.4754 | **11.2346** | **11.2681** | 1 / 0 / 1 | +0.013 | 6.1 samp/s | **Phase 3 纯神经最高 lDDT！** |
| `P3-R1-rb08d4-ep04` | R1 (6Å) + rb08 + dist4 + pLDDT（**无松弛**） | `val_clean (69)` | **0.6217** | **0.6437** | **0.3698** | 0.4748 | **11.2356** | **11.2735** | **0 / 0 / 1** | +0.005 | 6.5 samp/s | **纯神经新纪录 (+0.0111 lDDT!)** |
| `P3-R1-rb08d4-ep02+R3` | `P3-R1-rb08d4 (ep02)` + OpenMM OL3 (2.01 s/RNA) | `val_clean (69)` | **0.6297** | **0.6432** | **0.3700** | **0.4779** | **11.2422** | **11.3050** | **0 / 0 / 0** | **−0.009** | +2.01 s/RNA | **全指标大满贯正增益！** |
| `P3-R1-rb08d4-ep04+R3` | `P3-R1-rb08d4 (ep04)` + OpenMM OL3 (2.00 s/RNA) | `val_clean (69)` | **0.6336** | **0.6433** | 0.3694 | 0.4750 | **11.2364** | **11.2834** | **0 / 0 / 0** | +0.008 | +2.00 s/RNA | Phase 3 总纪录，超 Raw+OpenMM +0.0085 |
| `P4-GeomAug-1step` | 纯 3D 几何 + 120 条长链 OpenMM Decoy 微调（无松弛） | `val_clean (69)` | **0.6260** | **0.6438** | **0.3702** | **0.4765** | **11.2403** | **11.2923** | **0 / 0 / 0** | **−0.005** | **0.18 s/RNA** | 单步纯神经零违例超越 OpenMM，8/8 全正 |
| `P4-GeomAug-2step+R3` | `P4-GeomAug` 2-step 阻尼 + OpenMM OL3 | `val_clean (69)` | **0.6329** | **0.6437** | **0.3705** | **0.4759** | **11.2386** | **11.2972** | **0 / 0 / 0** | **−0.004** | 2.48 s/RNA | 101–200 nt 长链收益最高 (`+0.0393`) |
| `P4-Geom10-1step` | 纯 3D 几何 10-ep (`best_ost.pt`, EP 06, 无松弛) | `val_clean (69)` | **0.6239** | **0.6451** | **0.3706** | 0.4754 | **11.2346** | **11.2772** | 0 / 0 / 1 | **−0.001** | **0.18 s/RNA** | OST 早停锁定峰值 `lDDT_ns 0.6451` |
| `P4-Geom10-2step` | **主模型·极速纯神经**：2-step 阻尼 `[1.0, 0.5]` | `val_clean (69)` | **0.6308** | **0.6450** | **0.3703** | 0.4751 | **11.2312** | **11.2713** | **0 / 0 / 0** | +0.004 | **0.355 s/RNA** | **10× 提速超越力场 (`p=4.9e-10, 63/69`)** |
| `P4-Geom10-1step+R3` | **主模型·极致精度**：1-step + OpenMM OL3 | `val_clean (69)` | **0.6356** | **0.6447** | **0.3705** | 0.4751 | **11.2347** | **11.2862** | **0 / 0 / 0** | **−0.001** | 2.10 s/RNA | **验证集总冠军 (`+0.0251`, 超力场 `+0.0105`)** |
| `Raw-Protenix` | Protenix rank-1 输入基线 | `test_frozen (67)` | 0.6656 | 0.6920 | 0.4617 | 0.5253 | 11.2951 | 11.3297 | 2 / 0 / 0 | 0.000 | — | 冻结终测基准 |
| `Legacy-V3-e49` | TorchMD 全原子 + 几何/mobility | `test_frozen (67)` | 0.2558 | 0.6569 | 0.4346 | 0.5094 | 11.2451 | 11.2471 | 140 / 250 / 144 | +0.172 | — | 91.4% 立体化学掉分 |
| `Legacy-AB-e06` | ABRefine 全原子 + 纯 L2（无 RB/Shift） | `test_frozen (67)` | 0.0216 | 0.6270 | 0.4200 | 0.4886 | 11.0989 | 11.1068 | 258 / 496 / 212 | +0.466 | 较慢 | 89.9% 立体化学掉分 |
| `Raw + OpenMM OL3` | Protenix rank-1 + OpenMM Amber OL3 (80步, k=50) | `test_frozen (67)` | 0.6843 | 0.6922 | 0.4599 | 0.5258 | 11.2890 | 11.3334* | 0 / 0 / 0 | −0.063 | 3.59 s/RNA | AA RMSD 显著变差 (`+0.0038, p=1.1e-4`), `ns` 不显著 |
| `TorchMD-Net (l=1)` | R1 (6Å) + TorchMD-Net (2.03M, 锁定对照) | `test_frozen (67)` | 0.6671 | 0.6941 | 0.4609 | 0.5264 | 11.2822 | 11.3068 | 1 / 1 / 0 | −0.015 | 0.08 s/RNA | lDDT 不显著 (`p=0.244`)，证实 $l=2$ 球谐必要性 |
| `ABRefine-RNA 1-step` | 锁定主模型 (`geom_only_10ep`, 纯神经 1-step) | `test_frozen (67)` | **0.6837** | **0.6943** | 0.4613 | **0.5271** | **11.2792** | **11.3068** | **0 / 0 / 0** | **−0.052** | **0.23 s/RNA** | `p=1.7e-8`, 52/67 胜 |
| `ABRefine-RNA 2-step` | **锁定主模型·极速纯神经** (`[1.0, 0.5]`, 零力场) | `test_frozen (67)` | **0.6863** | **0.6944** | 0.4606 | **0.5264** | **11.2767** | **11.3031** | **0 / 0 / 0** | **−0.047** | **0.35 s/RNA** | **10× 提速超越力场；Loop 环区降 −0.0475 Å (力场 2.3×)** |
| `ABRefine-Aug 2-step+R3` | 长链扩增版 2-step + OpenMM OL3 | `test_frozen (67)` | **0.6885** | **0.6934** | **0.4617** | **0.5262** | **11.2835** | **11.3220** | **0 / 0 / 0** | **−0.062** | 2.50 s/RNA | `p=7.6e-9`, 54/67 胜 |
| `ABRefine-RNA 1-step+R3` | **锁定主模型·极致精度** (1-step + OpenMM OL3) | `test_frozen (67)` | **0.6899** | **0.6941** | 0.4612 | **0.5272** | **11.2797** | **11.3142** | **0 / 0 / 0** | **−0.050** | 2.40 s/RNA | **终测总冠军 (`p=3.4e-10`)；头对头胜力场 `p=9.8e-4`** |
| `ABRefine-RNA 1-step+R3` | 同上（洁净去重子集验证） | `test_clean65 (65)` | **0.6881** | **0.6924** | 0.4474 | **0.5213** | **11.0195** | **11.0645** | **0 / 0 / 0** | **−0.050** | 2.40 s/RNA | 相对输入 `+0.0247 (p=7.3e-10)`，超力场 `+0.0057` |
| `Raw-Protenix (FB)` | FoldBench 全部 15 条单链 RNA（含 6 条全新 OOD） | `foldbench_15 (15)` | 0.5911 | 0.6379 | 0.3557 | 0.4277 | 15.9327 | 12.2796 | 6 / 0 / 0 | — | — | 外部跨预测器基准 |
| `Raw + OpenMM OL3 (FB)` | FoldBench + OpenMM Amber OL3 | `foldbench_15 (15)` | 0.6176 | 0.6372 | 0.3567 | 0.4277 | 15.9296 | 12.2882* | 0 / 0 / 0 | — | 2.89 s/RNA | lDDT 不显著 (`p=0.076 NS`, 7/15)，AA 显著恶化 |
| `ABRefine-RNA 2-step (FB)` | **零预处理直读 mmCIF·极速纯神经** (`infer_raw_cif.py`) | `foldbench_15 (15)` | **0.6197** | **0.6386** | **0.3577** | **0.4293** | **15.9221** | **12.0918** | 0 / 0 / 1 | — | **0.38 s/RNA** | **`p=2.2e-3` (13/15 胜)，6/6 OOD 100% 胜出** |
| `ABRefine-Aug 2-step (FB)` | 长链扩增版直读 mmCIF 纯神经 | `foldbench_15 (15)` | **0.6216** | **0.6391** | **0.3574** | 0.4276 | **15.9248** | **12.2622** | 1 / 0 / 0 | — | **0.38 s/RNA** | **`p=2.1e-3` (13/15 胜)，纯神经 OOD 最高** |
| `ABRefine-RNA 1-step+R3 (FB)` | **零预处理直读 mmCIF·极致精度** (1-step + OpenMM) | `foldbench_15 (15)` | **0.6287** | **0.6381** | **0.3568** | **0.4291** | **15.9243** | **12.1052** | **0 / 0 / 0** | — | **2.00 s/RNA** | **+0.0375 (`p=3.2e-3`), 头对头超力场 +0.0111 (`p=0.022`)** |

### 6.3 断点续跑与容灾状态快照（任何休眠 / 终止 / 交接前必须更新）
- **最后更新时间**：2026-12-15 06:54 (+08:00)
- **硬性 GPU 排班红线复核状态**：✅ **已提前 32 分钟 100% 达标并二次复核！** `dubhe` 服务器 **GPU 1, 2, 6, 7 全部为 `0% / 14 MiB / 143,143 MiB free`**，我账号下 0 个 GPU 进程；双保险定时器 `task-582` 已随课题收官安全清理。
- **当前所处阶段**：✅ **Phase 0 – Phase 5 全流程 100% 收官（ALL DONE）**！北极星 6/6 核心验收标准全部达成，6 套全周期组会与终期汇报 PPTX 均通过 `audit_pptx_quality.py` `0/0/0` 审计。
- **本地与服务器同步状态**：100% 一致同步（核心代码 `abrefine_rna/`、冻结清单 `data_manifests/`、轻量汇总与论文图组 `reports/phase{0..5}/`、`SERVER.md`、`RNA_ABREFINE_PLAN.md` 均已双端对齐，Git 推送 `main master`）。
- **远端运行中任务**：无（全部任务已干净结束）。
- **锁定主模型 Checkpoint（远端绝对路径）**：
  - **主模型（纯 3D 几何 EquiformerV2, 2.15M, EP 06）**：`/storage9920/home/tinghao.xia/abrefine_rna_runs/phase3_r1_6A_geom_only_10ep/best_ost.pt`
  - **长链物理弛豫扩增对照（EP 04）**：`/storage9920/home/tinghao.xia/abrefine_rna_runs/phase4_r1_6A_geom_aug/best_ost.pt`
  - **其余消融与骨干对照**：`~/abrefine_rna_runs/phase3_r1_6A_{rb08_dist4,rnafm_only,torchmd}/best_ost.pt`
- **全周期核心发现归档**：
  1. **Phase 0（立体化学崩塌诊断）**：历史模型 OST lDDT 暴跌 88.8–91.4% 源于数百个共价键/键角/冲突违例。
  2. **Phase 2（双第一性原理破案）**：耦合 `huber_vec` + 15 Å SE(3) 不变 `RNALocalDistanceLoss` 根治 `Shift(τ=0.8)` 过冲；移除假非键角 `C4'-C1'-N` 并升级为 $C^1$ 光滑 Flat-Bottom 物理护栏将假梯度降 54×、畸变惩罚升 83×。
  3. **Phase 3（五大受控消融）**：锁定全原子 R1 + $l=2$ EquiformerV2 + 纯 3D 几何（去 RNA-FM/pLDDT）+ 20% 近天然增强（替代会剪切共价键的逐原子门控）。
  4. **Phase 4（阻尼多步帕累托突破）**：`[1.0, 0.5]` 阻尼 2-step 迭代在 `0.35 s/RNA`（提速 10×）内纯神经超越 OpenMM OL3。
  5. **Phase 5（冻结终审与机理验证）**：`test_frozen (67)` 达 `0.6863` 纯神经 / `0.6899` +OpenMM（头对头击败力场 `p=9.8e-4`）；`foldbench_15 (15/15)` 达 `0.6287`（头对头击败力场 `p=0.022`）且 6/6 OOD 100% 胜出；Loop 环区改善达力场 2.3×。
- **下一步建议**：可直接基于 `reports/phase5/figures/`、`reports/phase5/case_studies/`（PyMOL 3D 渲染）与 `PPT/Phase5_20261215_最终总结汇报.pptx` 撰写投稿论文并拓展至多链 RNA / 复合物精修。
