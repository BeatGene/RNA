# ~/abrefine_rna（新版模块化核心代码包，与本地强一致同步）
~/abrefine_rna/constants.py            RNA 原子词表与化学刚体分组常量
~/abrefine_rna/geometry/               向量化 FP32 批 Kabsch 与局部刚体 Frame 碱基重建
~/abrefine_rna/models/                 ABRefineRNAModel (EquiformerV2) 与 EMA 管理器
~/abrefine_rna/losses/                 Shift Loss 与 RNA-RB Loss（Phase 1 起持续完善）
~/abrefine_rna/evaluation/             一键六指标统一评测脚本 evaluate_suite.py
~/abrefine_rna/scripts/                官方切分构建、训练、评测与提速 Profiling 脚本
~/abrefine_rna/tests/                  核心单元测试（SE(3) 等变、FP32 稳定性、批 SVD 梯度）

# ~/data_manifests（冻结官方数据切分清单，与本地强一致同步）
~/data_manifests/val_clean.tsv             69 条严格无同源泄漏主验证集（Phase 1-4 唯一调参基准）
~/data_manifests/val_overlap.tsv           34 条与 train 同源重叠验证集（仅作辅助观察）
~/data_manifests/test_frozen.tsv           67 条冻结独立测试集（含 9 条 FoldBench 单链，锁死至 Phase 5）
~/data_manifests/foldbench_15.tsv          15 条 FoldBench monomer RNA 外部基准清单
~/data_manifests/split_audit_summary.json  全序列同源性审计汇总

# ~/reports（轻量化实验汇总表与图表，与本地强一致同步）
~/reports/phase0/                          Phase 0 双口径诊断与基线六指标汇总表（ost_cache 仅留远端）

# ~/Code_Flow_matching/evaluation/phase0_stereo_diagnosis（仅留远端的大体积 OST JSON 原始诊断目录）
~/Code_Flow_matching/evaluation/phase0_stereo_diagnosis/ost_no_stereo  510 组 OST --lddt-no-stereochecks 原始 JSON

# ~/miniconda3（核心 Conda 环境台账 — 2026-12-14 核验）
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

# ~/abrefine_rna（新版模块化核心代码包，与本地强一致同步）
~/abrefine_rna/constants.py            RNA 原子词表与化学刚体分组常量
~/abrefine_rna/geometry/               向量化 FP32 批 Kabsch 与局部刚体 Frame 碱基重建
~/abrefine_rna/models/                 ABRefineRNAModel (EquiformerV2) 与 EMA 管理器
~/abrefine_rna/losses/                 Shift Loss 与 RNA-RB Loss（Phase 1 起持续完善）
~/abrefine_rna/evaluation/             一键六指标统一评测脚本 evaluate_suite.py
~/abrefine_rna/scripts/                官方切分构建、训练、评测与提速 Profiling 脚本
~/abrefine_rna/tests/                  核心单元测试（SE(3) 等变、FP32 稳定性、批 SVD 梯度）

# ~/data_manifests（冻结官方数据切分清单，与本地强一致同步）
~/data_manifests/val_clean.tsv             69 条严格无同源泄漏主验证集（Phase 1-4 唯一调参基准）
~/data_manifests/val_overlap.tsv           34 条与 train 同源重叠验证集（仅作辅助观察）
~/data_manifests/test_frozen.tsv           67 条冻结独立测试集（含 9 条 FoldBench 单链，锁死至 Phase 5）
~/data_manifests/foldbench_15.tsv          15 条 FoldBench monomer RNA 外部基准清单
~/data_manifests/split_audit_summary.json  全序列同源性审计汇总

# ~/reports（轻量化实验汇总表与图表，与本地强一致同步）
~/reports/phase0/                          Phase 0 双口径诊断与基线六指标汇总表（ost_cache 仅留远端）

# ~/Code_Flow_matching/evaluation/phase0_stereo_diagnosis（仅留远端的大体积 OST JSON 原始诊断目录）
~/Code_Flow_matching/evaluation/phase0_stereo_diagnosis/ost_no_stereo  510 组 OST --lddt-no-stereochecks 原始 JSON

# ~/miniconda3（核心 Conda 环境台账 — 2026-12-14 核验）
~/miniconda3/envs/protenix-1.0.5  主训练与推理环境（PyTorch 2.7.1+cu126 + PyG + e3nn + gemmi + lightning）
~/miniconda3/envs/foldbench       官方四指标与立体化学评测环境（OpenStructure 2.8.0 `ost`）
~/miniconda3/envs/openmm_rna_ol3  RNA 物理松弛与 MD 扩增环境（OpenMM + Amber OL3）
~/miniconda3/envs/dynarna         轻量分析环境（PyTorch + Biopython）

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

