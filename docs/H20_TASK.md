# 复核 Gemini 实验与汇报

> **后续复核**　[重评报告](../reports/h20_audit/rescore/README.md)已覆盖 69 条验证集的五轮输出和 67 条测试集的 14 组结构。按编号评估后第 8 轮综合分最高，未重新推理，终测仍用原有结构。下文保留此前的核查记录，涉及旧参数的结果请与重评分开引用。

本次以可复查为验收标准。先由 Mac 读取 H20 原项目，核对训练历史、模型标识、冻结集、推理和松弛状态、OST 缓存与 CIF。每项结论区分原始记录、独立复算、尚待重跑三层。主表保留全部尝试，另给配对成功和序列筛查后的敏感性分析。原文件不覆盖，改动按批在本地提交并推送到 main/master。只提交代码、报告和派生表，排除账号配置、权重和原始快照。

## 2026-12-18 权限与运行边界

通过当前共享 SSH 连接检查路径权限和实际读取。旧家目录下 abrefine_rna、abrefine_rna_runs、data_manifests、Data_PT_V2/test、reports/phase5 目录可读可进入，无写权限。抽查脚本、权重、训练索引、结果表可读不可改，已将可读的证据下载至本机。Code_Flow_matching 为 0700，当前身份无权进入，原始缓存有缺口。权限结论针对抽查位置，未上传文件或试写。机器的 8 张 GPU 检查时均为 100% 利用率。

仅使用获准读取的项目路径。远端不写文件、不开 tmux、不跑 GPU。后续重推前需明确获准使用的独立目录、时间和卡号，在空闲且有授权时才启动。隔离新旧输出，记录软件版本、输入与权重哈希、逐条耗时与失败原因。先复查 9C6J、9ISV、8FB3、九次回退和随机对照，再扩至全部；任何新参数、失败修复与重评必须另表报告。检查点和运行日志不能替代从权重重推。

## 补查步骤

当前完整快照名为 snapshot.YQOkQ0Ze。每轮摘要校验要求快照中的训练文件哈希不变。refresh 包含训练摘要采集，原环境重新评分单独执行。旧快照没有逐轮摘要时先运行第一条命令。第二条仅在需要重新评分时运行，限定单线程 CPU 环境，不把新分数写回服务器。第三条离线验证当前快照的结构与旧 JSON 哈希、分数精度及已有重评记录。

```bash
bash reports/h20_audit/check_history.sh
bash reports/h20_audit/replay_ost.sh
bash scripts/h20_audit.sh verify
```

从 [16 项复核报告](../GEMINI_AUDIT_20261218.md)查看本次确认状态。只有原始结构、统计证据或补跑结果足以支持结论时才更新确认状态。

## Mac 命令

在仓库根目录启动。当前机器的连接参数已留在 Git 忽略的 reports/h20_audit/cache/connection。新机器通过环境变量 H20_USER、H20_SOCKET 指定获准身份及专用控制套接字，勿写入口令。Python 默认使用 ~/anaconda3/bin/python，可用 AUDIT_PYTHON 覆盖。需要 NumPy、SciPy，序列复核另需 Biopython 1.83。坐标回放依赖本机未跟踪的旧 CIF 和 viewer_manifest.json，缺失时不能完整复现。

```bash
bash scripts/h20_session.sh check
# 若 SSH 控制连接失效，先在交互终端执行 bash scripts/h20_session.sh connect
bash scripts/h20_audit.sh verify
# 需要重新从 H20 读取时再运行
bash scripts/h20_audit.sh refresh
```

在另一窗口查看本机进度可执行 `tail -f "$(ls -t reports/h20_audit/cache/verify-*.log | head -1)"`。任务结束以退出状态和报告计数为准。断线的 raw.part 不能用作证据，重新 refresh 将创建新快照。详见[本地审核](../reports/local_audit/README.md)和[服务器审核](../reports/h20_audit/RESULTS.md)。

## 独立的 CPU 复核命令

```bash
# 当前 Mac 的临时依赖在 /private/tmp 下，重启后可在独立环境安装对应发行版
PYTHONPATH=/private/tmp/rna_audit_1218 "$HOME/anaconda3/bin/python" -B reports/h20_audit/check_split.py
"$HOME/anaconda3/bin/python" -B reports/h20_audit/sensitivity.py
PYTHONPATH=/private/tmp/rna_audit_1218 "$HOME/anaconda3/bin/python" -B -m unittest abrefine_rna.tests.test_split_review abrefine_rna.tests.test_audit_evaluator
PYTHONPATH=/private/tmp/rna_openmm_840_audit "$HOME/anaconda3/envs/RL/bin/python" -B reports/h20_audit/replay_openmm.py
```

最后一条要求 OpenMM 8.4.0、NumPy 和原始脚本的匹配版本。仅排查错误，不写入正式实验目录，复跑会更新本机诊断表。详情见[记录与局限](../reports/h20_audit/RESULTS.md)。
