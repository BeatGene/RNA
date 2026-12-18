# 单链复核：9C6J、9ISV 的 .pt 对应关系和 OST 配对

这两例都只有一对 RNA 链，配对差异发生在链内部。test67 可读的 603 行 OST 缓存均只映射一对链。此前第 11 项的多链问题只涉及单独评估的 FoldBench15，其中多链的 8FB3、8FZA、8UTG、8V1I、9BUN 均不在 test67 中。其余额外 ID 8XZR 是另一种情况，它与 8XZO 序列相同。

## 直接读取两份服务器 .pt

按 test_frozen.tsv 的 seed 和 sample 取 9C6J 的 307/0、9ISV 的 313/3。两份文件记录的参考序列均来自 entity_poly_seq，与预测的完整序列一致。prediction_to_native_residue_index 逐位映射，分别覆盖 495/495、580/580 位。核对了原始 CIF 对应行的链、标签位置、原子名和坐标，实验端按 .pt 保存的刚体变换后复核。没有发现这两份 .pt 的对应关系出错。

[生成脚本](../../Code_Flow_matching/scripts/build_refinement_pt.py#L450)按完整序列匹配。[坐标和掩码](../../Code_Flow_matching/scripts/build_refinement_pt.py#L916)按同残基、同原子名构造。未观测原子的 pos 由 pos_pred 初始化，必须应用 target_mask。pre_refinement_aligned_rmsd 来自配对重原子，不能与单独重拟合的 C3′ RMSD 直接比较。[导出脚本](../../abrefine_rna/scripts/export_cif.py#L52)只把坐标写回预测 CIF。OST 接收两个结构文件，不读取 .pt 的映射和掩码。

## 同一批实验坐标，仅换预测端位置

使用 H20 原有 OST 环境的 Scorer.rigid_mapping 对原始输入和两步结构分别重新评分，4 次均核对 CIF 文件哈希和刚体比对的每一对位置。下表为原始输入。每个 C3′ 数值都只用相应 C3′ 原子重新做 Kabsch 刚体拟合，单位 Å。[数值与 .pt 哈希](single_chain.tsv)还包括两步模型。[残基明细](single_chain_pairs.tsv)按实验 label_seq_id 逐行列出作者编号和两个预测位置，缺少配对用短横线表示。

|靶标|全部有效 C3′，按 .pt|固定实验端数量|同一批，按 .pt|同一批，按 OST 序列比对|位置相异|
|---|---:|---:|---:|---:|---:|
|9C6J|387 对，1.653|373|1.634|28.417|62|
|9ISV|351 对，27.813|339|28.045|51.487|136|

9C6J 无实验 C3′ 的完整序列位置为 312–395、472–495。实验第 396 位在 CIF 中的 label_seq_id 是 396，auth_seq_id 是 313。按 .pt 配预测第 396 位，序列比对配预测第 313 位。预测 313 所对应的真实实验位置本来没有坐标。两处都是 A，仅凭碱基种类不能区分。作者编号有时相同，不能据此推断 OST 按作者编号配对。

9ISV 缺少 1–5、209–332、357–423、475–504、578–580 的实验 C3′。实验第 333 位按 .pt 配预测第 333 位，序列比对配预测第 209 位。两处都是 G。即使按已知位置，这个输入仍有约 27.8 Å 偏差，不应把全部误差都归给评测。

## 对第 10、11 项的影响

两例的旧全原子函数也使用 OST 普通序列比对。输入 9C6J 的重原子配对数从 .pt 的 8,324 变成 7,986，RMSD 从 1.772 变成 28.036 Å。9ISV 从 7,537 变成 7,198，分别为 27.618 和 50.701 Å。这是单链内部配对差异，修复多链只取第一对的问题不会消除它。首位 GTP 的过滤是另一个问题，这两个靶标均未触发。

精修任务可以并列报告两种结果。保留 OST 默认值用于比较公开评测流程，另按 .pt 的已知对应和共同有效原子评估同一构象前后变化。若直接计算 C3′，先在 target_mask 内选择 C3′ 再单独拟合。用已经按全部重原子拟合过的坐标直接计算 C3′ 距离得到的是另一口径。这里仅核查两份 .pt，不自动推广至所有样本，也不建议全局强制使用作者编号对齐。

## 复核方法

原始文件只留在本机被忽略的 cache/pt_check 下。按 Data_PT_V2/test 相对路径保存 9c6j/seed_307/sample_0.pt 和 9isv/seed_313/sample_3.pt。远端使用原项目 foldbench 环境的 Python 以 -IB 从标准输入执行 [inspect_single_chain_remote.py](inspect_single_chain_remote.py)，禁用 GPU，将标准输出在本机保存为 cache/pt_check/replay.log。该步骤从 Data_V1 或 Data_V2 的预测目录和 pdb_data 读取原始 CIF，不依赖旧评分缓存。用本机装有 NumPy 和 PyTorch 的 Python 从仓库根目录运行 `python -IB reports/h20_audit/single_chain.py`，需要当前审计快照和旧 CIF。脚本对输入文件、.pt 有效坐标、序列、映射及 RMSD 逐一断言，生成两份 TSV。
