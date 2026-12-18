> **2026-12-18 复核更新**　[实验复核](reports/h20_audit/RESULTS.md)、[新版组会汇报](PPT/ABRefine_RNA_实验复核与组会汇报_20261218.pptx)和[运行边界](docs/H20_TASK.md)优先。下文旧排班、账号和启动命令为历史记录。当前 H20 仅限只读，不自动启动训练或松弛。

# ~/abrefine_rna（新版模块化核心代码包，历史路径）
~/abrefine_rna/constants.py            RNA 原子词表与化学刚体分组常量
~/abrefine_rna/geometry/               向量化 FP32 批 Kabsch、共识刚体模板与局部 Frame 碱基重建
~/abrefine_rna/models/                 ABRefineRNAModel (l=2 EquiformerV2, 2.15M)、TorchMDNetRNAModel (l=1 对照, 2.03M) 与 EMA 管理器
~/abrefine_rna/losses/                 Huber/Shift Loss、C¹ 平底物理护栏 RNA-RB Loss、SE(3) 不变 15 Å RNALocalDistanceLoss
~/abrefine_rna/evaluation/             一键六指标统一评测脚本 evaluate_suite.py（OpenStructure 2.8.0 双口径 + Wilcoxon + Bootstrap CI）
~/abrefine_rna/scripts/                train_abrefine.py、infer_iterative.py、infer_raw_cif.py、openmm_short_relax.py、build_phase4_aug_decoys.py 等
~/abrefine_rna/tests/                  6 项核心单元测试（SE(3) 等变、FP32 稳定性、批 SVD、LocalDist 不变性、平底护栏梯度）

# ~/data_manifests（冻结官方数据切分与索引清单，历史路径）
~/data_manifests/val_clean.tsv                 69 条通过既定序列筛查的主验证样本（Phase 1-4 唯一调参基准）
~/data_manifests/val_overlap.tsv               34 条与 train 同源重叠验证集（仅作辅助观察）
~/data_manifests/test_frozen.tsv               67 条冻结测试集（9 条与 FoldBench 同 ID，另见 3 条训练重叠风险）
~/data_manifests/foldbench_15.tsv              15 条 FoldBench，含 5 个多链映射，6 条 ID 不在 test67 中
~/data_manifests/split_audit_summary.json      全序列同源性审计汇总
~/data_manifests/train_pt_index.json           758 条训练 PDB / 151,220 个多尺度 decoy 快速索引（Phase 1）
~/data_manifests/train_pt_index_phase4_aug.json 训练集内 40 条最长 RNA (174–704 nt) × 3 = 120 条 OpenMM 物理弛豫长链扩增索引（Phase 4）

# ~/abrefine_rna_runs（仅留远端的完整训练权重、推理结构与终审产物）
~/abrefine_rna_runs/phase3_r1_6A_geom_only_10ep/best_ost.pt  【唯一锁定主模型】纯 3D 几何 EquiformerV2 (2.15M, EP 06, OST 早停锁定)
~/abrefine_rna_runs/phase4_r1_6A_geom_aug/best_ost.pt        【长链扩增对照】基于 120 条长链 OpenMM Decoy 热启微调 (EP 04)
~/abrefine_rna_runs/phase3_r1_6A_rb08_dist4/best_ost.pt      Phase 3 消融代表权重（含 pLDDT，rb08+dist4）
~/abrefine_rna_runs/phase3_r1_6A_rnafm_only/best_ost.pt      Phase 3 特征消融权重（+RNA-FM）
~/abrefine_rna_runs/phase3_r1_6A_torchmd/best_ost.pt         Phase 3.4 骨干对照权重（l=1 TorchMD-Net, 2.03M）
~/abrefine_rna_runs/phase4_aug_decoys/                       40 条最长训练 RNA 的 120 个 OpenMM 弛豫与平滑扰动 decoy (.pt)
~/abrefine_rna_runs/phase5_test_frozen/                      Phase 5 test_frozen (67) 全部 12 组模型精修输出结构 (.cif)
~/abrefine_rna_runs/phase5_foldbench_15/                     Phase 5 foldbench_15 (15/15) 零预处理直接 mmCIF 精修结构 (.cif)

# ~/reports（轻量化实验汇总表、分层统计与 300-DPI 图表，历史路径；ost_cache 仅留远端）
~/reports/phase0/                          Phase 0 双口径诊断与基线六指标汇总表
~/reports/phase1/                          Phase 1 刚体模板、11.8× 提速 Profiling 与 Gate 1 冒烟验证
~/reports/phase2/                          Phase 2 R1 vs R2 vs R3 范式对决、Flat-Bottom 审计与图表
~/reports/phase3/                          Phase 3 五大单因素受控消融汇总表与图表
~/reports/phase4/                          Phase 4 阻尼多步迭代、长链扩增与验证集冠军锁定汇总表与图表
~/reports/phase5/                          Phase 5 冻结终测（test_frozen 67 / clean65 / foldbench_15）、Stem vs Loop 分层与 5 组 Case Study CIF

# ~/Code_Flow_matching/evaluation/phase0_stereo_diagnosis（仅留远端的大体积 OST JSON 原始诊断目录）
~/Code_Flow_matching/evaluation/phase0_stereo_diagnosis/ost_no_stereo  510 组 OST --lddt-no-stereochecks 原始 JSON

# ~/miniconda3（核心 Conda 环境台账 — 2026-12-15 核验）
~/miniconda3/envs/protenix-1.0.5  主训练与推理环境（PyTorch 2.7.1+cu126 + PyG + e3nn + gemmi + lightning）
~/miniconda3/envs/foldbench       官方四指标与立体化学评测环境（OpenStructure 2.8.0 `ost`）
~/miniconda3/envs/openmm_rna_ol3  RNA 物理松弛与 MD 扩增环境（OpenMM + Amber OL3）
~/miniconda3/envs/dynarna         轻量分析环境（PyTorch + Biopython）

# ~/Code
~/Code/FoldBench FoldBench代码

~/Code/pipeline_reports日志所在地 不像本地分类存放

~/Code/predict_protenix 生成decoy的脚本代码

~/Code/Protenix Protenix代码

~/Code/RNA-FM RNA-FM代码

~/Code/RNA_FM_pipeline 用RNA-FM生成残基embedding的脚本代码

~/Code/Split_RNA_dataset 划分数据集的脚本代码

# ~/Code_Flow_matching
模型以及跑的wandb、log所在地

~/Code_Flow_matching/checkpoints 历次训练权重保存

~/Code_Flow_matching/config      每次训练的yaml配置文件

~/Code_Flow_matching/etflow      模型

~/Code_Flow_matching/evaluation  评估测试结果

~/Code_Flow_matching/logs        每次固定创建的文件夹 实际上没有内容

~/Code_Flow_matching/scripts     应该只保留train utils build_refinement_pt三个py文件

~/Code_Flow_matching/training_logs 每次的log与pid

~/Code_Flow_matching/wandb        wandb文件

# ~/Data_FM
~/Data_FM/model_cache模型权重

~/Data_FM/RNA_FM_embeddings 2241个残基embedding

# ~/Data_PT_V2
.pt文件  其中验证集和测试集只选200个里面ranking_score最高的

文件结构 ~/Data_PT_V2/{train | val | test | holdout_foldbench_val_homology}/{PDB_id}/{seed_xxx}/.pt

# ~/Data_PT_V2_all_candidates_20261013
.pt文件  验证集和测试集的200个

文件结构 ~/Data_PT_V2_all_candidates_20261013/{val | test}/{PDB_id}/{seed_xxx}/.pt

# ~/Data_PT_V2_RMSD_GT30
额外保存RMSD>30Å的pt 这些pt不进入数据集 但是保存在这里

文件结构 ~/Data_PT_V2_RMSD_GT30/{train | val | test | holdout_foldbench_val_homology}/{PDB_id}/{seed_xxx}/.pt

# ~/Data_V2
第二次划分数据集的产物 包含有置信度的decoy 50*4

文件结构 ~/Data_V2/{train | val | test | holdout_foldbench_val_homology}/{PDB_id}/{seed_xxx}/{predictions}/{.cif 与 置信度文件}

其中为了把foldbench的PDB移动到测试集中，同时保证数据不泄露，把原来验证集中同源的PDB移动到holdout_foldbench_val_homology中了

# ~/Json_data
~/Json_data/Complex_json中有prep_output_xxxx的样式文件夹2227个

~/Json_data/Foldbench_evaluation是评估报告，用到的就是~/Json_data/Foldbench_predictions

~/Json_data/Foldbench_predictions下保存的是5*5的protenix采样，是我们希望用来检验protenix预测RNA构象的能力的

~/Json_data/Simple_json中有xxxx.json的样式文件2241个，对应~/pdb_data中2241个cif 有xxxx-final-updated.json样式文件2227个，表示protenix成功prep的只有2227个

# ~/miniconda3
服务器的conda环境

# ~/pdb_data
一共包含2241个.cif(纯RNA)

# ~/pdb_data_mixed
一共包含77个杂牌cif文件。还有一个记录杂牌PDB_id的txt

# ~/protenix_data
~/protenix_data/checkpoint包含protenix的权重protenix_base_default_v1.0.0.pt

~/protenix_data/common包含protenix所需要的common数据

~/protenix_data/rna_msa

~/protenix_data/rna_msa_sequence_cache

~/protenix_data/search_database包含prep进行search的四个数据库

~/protenix_data/search_database_legacy包含之前进行prep进行search的几个数据库(因为复用了1979的数据，所以把和现在不一样的数据库拿过来了)


---

# 备选 / 空窗期计算节点：`rtx3090`（`root@10.176.26.91 -p 8`）

- **状态说明**：当主节点 `dubhe`（H20）暂时不可达时使用；本机 `~/.ssh/config` 已配置免密别名 `Host rtx3090`（使用 `~/.ssh/id_rsa` 直连，无需 ControlMaster 输密码）。
- **硬件规格**：64 核 CPU / 220 GiB 内存（可用 ~179 GiB）/ **6 × NVIDIA GeForce RTX 3090（每卡 24 GiB）** / 持久化用户目录 `/remote-home/tinghaoxia/True_XiaTinghao`（GPFS 盘可用 ~1.5 TB，容器重启不丢失；容器根分区 `/` 剩余 4.6 TB 仅作临时缓存，**所有相关文件统一存放在 `/remote-home/tinghaoxia/True_XiaTinghao/` 下**）。
- **GPU 使用硬性红线**：**最多同时占用 3–4 张 RTX 3090**（至少保留 2 张空卡给实验室其他人），严格通过 `CUDA_VISIBLE_DEVICES` 显式绑定，并在单卡 24 GiB 下调小 `max_atoms_per_batch`（4000–5000）配合梯度累积或 `checkpoint_blocks=true`。
- **Python 环境与无外网约束**：
  - 预装环境：`/opt/conda_pt2`（Python 3.10 + **PyTorch 2.2.1 + CUDA 可用** + `numpy 1.26.3` + `scipy 1.15.3` + `yaml 6.0.1` + `matplotlib 3.10.9`）；
  - 节点直连外网受限（`Errno 99`）：缺失的轻量包（`e3nn`, `biopython`, `pandas`, `pytest` 等）统一在本机 Mac 下载 Linux x86_64 / Python 3.10 wheel 后传至 `rtx3090:/remote-home/tinghaoxia/True_XiaTinghao/wheels/` 离线安装（注意不要覆盖已装的 CUDA 版 `torch 2.2.1`）。
- **持久化目录（2026-12-16 已全部搬迁至 `/remote-home/tinghaoxia/True_XiaTinghao/` 并完成核验）**：
  - `/remote-home/tinghaoxia/True_XiaTinghao/RNA`（11 MB）：同步的项目源码（含 N4 CCD 模板、N5/N6/N8/N1 核心模块、N2 INF 评测器、`abrefine-rna` CLI、`scripts/h20_resume_kit/` 与 `reports/phase6_prep/`），已可编辑安装并全部通过 15/15 单元测试
  - `/remote-home/tinghaoxia/True_XiaTinghao/wheels`（21 MB）：离线安装 wheel 缓存（11 个 py310/manylinux2014 wheel，未覆写 CUDA `torch 2.2.1`）
  - `/remote-home/tinghaoxia/True_XiaTinghao/work/local_cifs`（547 MB）：从本机同步的 `val (103)` + `test_frozen (67)` 850 个真实 `.cif`
  - `/remote-home/tinghaoxia/True_XiaTinghao/work/QRNAS-master`（5.0 MB）：离线编译好的官方 `QRNA` 二进制与 Amber 力场参数目录
  - `/remote-home/tinghaoxia/True_XiaTinghao/work/runs/qrnas_test_frozen`（16 MB）：`test_frozen (67)` 的 QRNAS-500 尝试（38 完整、10 超时部分、19 超时回退） `.cif`（留存待 H20 开放后一键过 OST 2.8.0 并入主表；原 `/root/{RNA,work,wheels}` 已清理，6 张 GPU 占用 `0 MiB / 0%`）
