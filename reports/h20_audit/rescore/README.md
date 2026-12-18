# 按 .pt 残基对应关系重评已有精修结构

2026-12-18 · [复核总报告](../../../GEMINI_AUDIT_20261218.md) · [两例单链对照](../SINGLE_CHAIN.md)

## 评分约定

使用 H20 原 foldbench 环境中的 OpenStructure（OST）对已有坐标重评。保持原始 CIF、训练权重和旧报告不变。未运行模型、训练、松弛或 GPU 任务。服务器只读。归档结构通过 SSH 标准输入进入匿名内存，服务器不创建输出目录。表中每行给出评分模块、模型 CIF、实验 CIF、.pt 和监督原子列表的 SHA-256。

1. 以划分表的 PDB ID、seed 和 sample 定位 Data_PT_V2 中的 .pt，使用已有 prediction_to_native_residue_index、两端 label_seq_id 及 target_mask。预测 CIF 按 .pt 中的原子行号取得链、残基和原子名。对相同靶标使用同一套监督原子。没有用作者编号，也没有把未监督的占位坐标作为实验值。
2. OST Scorer 设置 resnum_alignments=True，核酸与蛋白最短长度均为 4，保留默认立体化学检查。验证普通和刚体比对的链 ID，逐对检查两者均符合 .pt 对应关系，且配对集合一致。OST 可以因骨架不完整或非标准残基剔除部分位置。pt_c3 是受监督的 C3′ 数目，ost_c3 是实际参与的数目，excluded 列出遗漏位置。要求同一靶标跨方法的集合一致。lDDT 使用普通比对，GDT-TS 和 C3′ RMSD 使用刚体比对。TM-score 使用该版 OST 内置 USalign 的独立结构比对，不能宣称它强制使用 .pt 对应。
3. 全原子 RMSD 使用 .pt 中 target_mask 为真的全部重原子，经 OST 读取坐标后用 SuperposeSVD 独立拟合。原子必须全部存在，不静默缩减为各自的交集。输入结果与生成 .pt 时的 pre_refinement_aligned_rmsd 误差要求小于 0.002 Å。全原子和实际参与的 C3′ 分别经 NumPy 双精度 Kabsch 复核，两个拟合不能混用。OST 的 C3′ 分数与同配对的独立拟合容差为 0.001 Å。全原子使用全部受监督原子，即便其中有些位置未进入 OST 的骨架评分。
4. [提取索引](pt.py)、[本地准备](prepare.py)、[只读评分](score.py)、[结果检查](tabulate.py)均可查阅。原始输入来自本地 rank1_foldbench_v3e49_abe06_20261210_155348 存档，实验参考来自 H20 pdb_data。验证输出来自 phase3_r1_6A_geom_only_10ep 的 val_cifs_epXX。仅在指定本地缓存目录保存中间数据。重跑相同任务时仅补缺失或报错项，变更数据或代码后使用空缓存。

在仓库根目录运行以下命令。需要在被忽略的 reports/h20_audit/cache/connection 配好已有连接的 H20_USER 与 H20_SOCKET，并备好本地旧结构存档。

```bash
bash reports/h20_audit/rescore/run.sh val pt
bash reports/h20_audit/rescore/run.sh val score
python3 -B reports/h20_audit/rescore/tabulate.py val
```

## 验证集

[逐结构分数](val_scores.tsv) · [五轮汇总](val_summary.tsv) · [历史日志](../../phase4/geom_only_10ep_metrics_history.json)

选模沿用原公式，即精修后的平均 lDDT 加上 0.05 倍平均 C3′ RMSD 降幅。每个靶标等权。selection 使用完整精度，rounded_selection 为模拟历史精度的敏感性检查，先将单条 OST 分数保留三位小数，再将平均 lDDT 及平均降幅各保留四位后代入公式。只在五个已有轮次之间选优。

|轮次|平均 lDDT|平均 TM-score|平均 GDT-TS|平均 C3′ RMSD（Å）|平均全原子 RMSD（Å）|综合分|
|---|---:|---:|---:|---:|---:|---:|
|输入|0.614410|0.369754|0.475808|11.222286|11.285178|—|
|2|0.616876|0.369620|0.476498|11.212980|11.274410|0.617341|
|4|0.626147|0.370615|0.477368|11.208838|11.266280|0.626820|
|6|0.627874|0.370593|0.475504|11.202927|11.251194|0.628842|
|**8**|**0.628692**|0.369106|0.474613|11.202444|11.241337|**0.629684**|
|10|0.627361|0.368970|0.474167|11.201684|11.237393|0.628392|

69 个输入和 345 个输出全部通过检查。7KVT、7KVU、7KVV、7UQ6、7UZ0 各有首位 C3′ 未进入 OST，比对覆盖范围在六组间一致。原始输入曾因旧 Python 无 os.memfd_create 而读取失败，补评后 414 个唯一组合均有五项有效分数。原外层脚本在运行时编辑后退出报错，已通过 bash 语法检查和结果完整性检查。

**最佳轮次从 6 变为 8**。第 8 轮综合分高出 0.000843，按历史精度模拟为 0.629690 对 0.628870。此处按验证集均值排序，不能据此宣称第 8 轮显著优于第 6 轮或测试集也会改善。历史 best_ost.pt 及其已有测试结果仍属于原选模流程，未替换权重，也未重新推理。

### 立体化学过滤后的实际比对

OST 的默认 lDDT 还会使用立体化学过滤后的 stereochecked_aln。刚体对应正确不足以证明这一步正确。为此对两套数据的每份结构另取实际传入 lDDT 的配对，逐个检查是否属于 .pt 映射。使用旧参数重评验证输入及第 6、8 轮，除 resnum_alignments 外设置相同。

|组别|默认配对平均 lDDT|默认配对有错位的靶标|按编号平均 lDDT|按编号有错位的靶标|
|---|---:|---:|---:|---:|
|输入|0.610599|27/69|0.614410|0/69|
|第 6 轮|0.623867|16/69|0.627874|0/69|
|第 8 轮|0.623582|18/69|0.628692|0/69|

例子为 7Y2B。原始 13 个位置均有实验 C3′。第 6、8 轮经立体化学过滤后，默认比对分别有 6、5 对位置错开，lDDT 为 0.392685、0.398492。按编号的 10 对均与 .pt 一致，lDDT 为 0.496551、0.480318。该例第 6 轮的增幅更大，不能用一个靶标概括全组排序变化。

## 测试集

使用 [test_frozen.tsv](../../../data_manifests/test_frozen.tsv) 中的 67 个靶标和指定的输入构象。[原表](../../phase5/eval_test_frozen_67/per_target.tsv)覆盖 12 组。原始输入、v3_epoch49 和 abrefine_epoch06 从本地归档读取，其他组来自 H20 的 phase5_test_frozen。增加同目录下 abrefine_aug_1step、rb08d4_1step 两组已有中间结构，能直接对照相应的松弛输出。abrefine_epoch06 是旧版模型，和本次重选的主模型轮次分开。独立的 Phase 6 QRNAS 只有本地运行与 INF 记录，在所查 H20 目录未找到可读 CIF，未用旧数填充。

[逐结构评分](test_scores.tsv) · [各组汇总](test_summary.tsv) · [过滤后的实际配对](stereo_pairs.tsv) · [OpenMM 运行状态](../openmm_status.tsv)

```bash
bash reports/h20_audit/rescore/run.sh test pt
bash reports/h20_audit/rescore/run.sh test score
python3 -B reports/h20_audit/rescore/tabulate.py test
python3 -B reports/h20_audit/rescore/check_test.py
bash reports/h20_audit/rescore/stereo.sh
python3 -B reports/h20_audit/rescore/check_stereo.py
```

共 938 份结构，五项分数全部可得。每组的全原子 RMSD 使用合计 190,365 个受监督重原子。与 .pt 内输入全原子 RMSD 的最大绝对差，验证集为 0.0000243 Å 以内，测试集为 0.0000227 Å 以内。原表 804 个 TM-score 均在三位小数的舍入范围内。所有 21 组 OpenMM 失败输出的五项分数均与松弛前一致。9C6J 和 9ISV 在本轮的输入与两步评分复现了[独立配对实验](../metric_sensitivity.tsv)的四个 OST 指标。

- 7WIA、7WII、8V1H、8VCI、8VT5、8XZO、9DE7、9EWW、9UW0 的第 1 位和 9ELY 的第 4 位在 .pt 有 C3′ 监督，OST 过滤后未用于刚体评分。其余位置与 .pt 对应。14 组方法使用相同的刚体配对集合。
- 与此前[按 CIF 共同原子拟合](../fixed.tsv)的 335 行对照，45 行的全原子 RMSD 相差超过 0.001 Å。7WIA、7WII、8V1H、8VT5、8XZO、9DE7 各少用 12 个原子，9G4R 少 1 个，9L8F 少 8 个，9UW0 少 15 个。这些差异来自监督原子范围。新报告不沿用 CIF 交集值。
- 立体化学过滤后，旧 abrefine_epoch06 有 21 条、旧 v3_epoch49 有 15 条没有可比残基，OST 的实际 lDDT 为零。另外分别有 9 条、1 条在仍有配对的情况下得到零分。第一次过滤后复核脚本假设存在一条非空比对，因而在空比对时报错。已针对两组旧模型重跑 134 份结构以区分两种情况。最终脚本显式处理空比对，要求 OST 确实返回零才接受。未以零填充失败任务。旧模型均值应结合此限制解释。

两套数据共 1,352 行。按模型与 OST 文件哈希关联复核，逐行 lDDT 一致。过滤后共核对 159,183 对残基，未发现与 .pt 矛盾的位置。零配对单独保留。验证集输入和第 6 轮共 138 条旧参数 lDDT 均复现历史分数的三位小数。
