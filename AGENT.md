# AGENT.md — 项目协作与自动化执行规范

本文件用于描述在本项目（`RNA`）中必须遵守的工作规则、重构与 Git 规范、实验室服务器同步规则、性能与上下文管理以及长时任务容灾逻辑。

---

## 1. 文件操作、重构权限与沟通规范

1. **临时文件直接清理，正式新增写入提交信息**：任务中产生的临时/中间文件在不再需要时**直接删除**，不要遗留；每过一个阶段做 Git 提交时，在提交信息正文中写明本阶段新增、移动、重构或删除了哪些正式文件及原因即可。
2. **授权规范化重构**：允许按软件工程与科研项目最佳实践，对当前项目文件夹进行整体整理与重构（移动位置、重命名、修改内容、归档历史文件、补充 `.gitignore`、删除废弃测试/缓存文件如 `.DS_Store` 和 `__pycache__`）；历史有价值的组会材料优先归档（如 `PPT/archive/`）而非误删。
3. **默认直接执行**：需求明确时，直接执行文件创建/修改/保存、重构、命令运行与结果验证，不再反复停下来征求口头同意（仅在用户主动使用 `/plan`、存在明显需求歧义，或涉及不可逆误删核心数据/强制覆盖远程历史如 `git push --force` 时先确认）。
4. **命令可直接复制**：需要用户在本地终端手动运行的命令，必须放在独立代码块中并保持**单行完整**，避免多余换行导致复制出错。
5. **每阶段产出组会 PPT（强制使用 `ppt-make` skill）**：每完成一个阶段（Phase）并达成 Gate 后，必须先读取并严格遵循 `ppt-make` 技能（`/Users/fudanxth/.gemini/config/skills/ppt-make/SKILL.md`），将该阶段的背景、方法改动、量化指标对比表、可视化图表、误差分析与下阶段计划做成中文组会 PPTX，保存至 `PPT/` 目录（如 `PPT/Phase{N}_{YYYYMMDD}_组会汇报.pptx`）并完成版面审计。

---

## 2. Git 提交与推送规范

- **远程仓库**：`main` → `git@github.com:BeatGene/RNA.git`，主分支：`master`。
- **提交信息清晰明确**：沿用日期前缀格式（如 `2026.12.14 refactor: ...` / `feat:` / `fix:` / `exp:` / `docs:`），标题简明概括主旨，正文明确列出：
  - 本阶段新增 / 移动 / 重构 / 删除的关键文件清单；
  - 核心代码改动或实验指标摘要。
- **按主题清晰提交**：若工作区存在无关未提交改动，使用指定路径隔离提交（`git add <files> && git commit --only -m "..." -m "..." -- <files>`）；重构完成后确保 `.gitignore` 覆盖 `.DS_Store`、`__pycache__/`、`*.pyc` 等无关文件。
- **提交与推送核验**：提交后执行 `git show --stat HEAD` 检查，再执行 `git push main master` 并校验 `git rev-parse HEAD && git rev-parse main/master` 一致。

---

## 3. 实验室服务器（Dubhe）连接、同步与资源规范

### 3.1 连接配置与常用命令
- **服务器地址**：`tinghao.xia@dubhe.lglab.ac.cn`，端口：`32344`。
- **本地复用配置**：`~/.ssh/config` 已配置 `Host dubhe dubhe.lglab.ac.cn` 的 `ControlMaster` 长连接复用与心跳保活（socket 路径：`~/.ssh/sockets/dubhe.sock`，`ControlPersist yes`，`ServerAliveInterval 30`，`ServerAliveCountMax 20`）。
- **常用命令**：
  - 检查复用通道是否在线：
    ```bash
    ssh -O check dubhe
    ```
  - 若通道断开（如本机休眠或切换 Wi-Fi），提示用户在本地终端运行以下命令输入一次密码恢复（**禁止在对话中索要或存储密码**）：
    ```bash
    ssh -fMN dubhe
    ```
  - 远程执行命令并读取返回：
    ```bash
    ssh -o BatchMode=yes dubhe "<remote_command>"
    ```
  - 上传文件到服务器：
    ```bash
    scp -o BatchMode=yes <local_path> dubhe:<remote_path>
    ```
  - 从服务器下载文件到本地（支持 `dubhe:` 简写或完整地址）：
    ```bash
    scp -P 32344 -o BatchMode=yes "tinghao.xia@dubhe.lglab.ac.cn:<remote_path>" <local_dir>
    ```
  - 代码/配置同步（推荐 `rsync` 保证两端一致）：
    ```bash
    rsync -avz --exclude='__pycache__' --exclude='.DS_Store' -e "ssh -o BatchMode=yes" <src> <dst>
    ```

### 3.2 本地与服务器信息一致性规则
- **必须保持代码与元信息一致，但不盲目下载大文件**：
  - **强一致项（双向同步）**：源码、YAML 配置、训练/评估脚本、评估汇总表（`.tsv/.csv/.json`）、关键可视化图（`.png`）以及文档（`AGENT.md`、`SERVER.md`、`RNA_ABREFINE_PLAN.md`）。每次在服务器启动训练或评测前，确认远端代码与本地最新提交一致（严禁本地改完忘记同步到服务器，或在服务器热修后忘记回传本地）。
  - **仅留远端项（按路径登记）**：大型数据集（`.pt`、`Data_V2`、`Data_FM`）、模型权重（`checkpoints/*.ckpt`）、大压缩包与完整训练原始日志**保留在服务器**，无需全量下载到本地；只需在 `SERVER.md` 与 `RNA_ABREFINE_PLAN.md` 台账中准确记录远端绝对路径、大小、时间戳及对应 Git commit，保持两边信息 100% 对齐。

### 3.3 资源分配与训练性能优化
- **主节点 `dubhe`（8 × H20 140 GiB）**：无 Slurm 调度器的共享 GPU 容器节点（192 核 CPU / 2.0 TiB 内存 / 8 × NVIDIA H20-3e 140 GiB 显存）。
- **备选 / 空窗期节点 `rtx3090`（`ssh rtx3090`，即 `root@10.176.26.91 -p 8`）**：64 核 CPU / 220 GiB 内存 / 6 × RTX 3090（24 GiB）/ 持久化目录 `/remote-home/tinghaoxia/True_XiaTinghao`（GPFS 共享盘，剩余 ~1.5 TB，容器重启不丢失；原生 `~/.ssh/id_rsa` 免密直连，节点无外网，`/opt/conda_pt2` 已装 PyTorch 2.2.1 + CUDA）。
  - **硬性用卡与存储红线**：在 `rtx3090` 上**最多同时使用 3–4 张 RTX 3090**（至少留 2 张空卡）；所有持久化代码、数据与实验产物统一放在 `/remote-home/tinghaoxia/True_XiaTinghao/{RNA,work,wheels}`（不留存在易失的容器 `/root` 下，严禁触碰 `/remote-home/tinghaoxia` 中其他目录）。
  - **离线装包**：缺失依赖（如 `e3nn`, `biopython`, `pandas`, `pytest`）在本机 Mac 下载 Linux x86_64 wheel 后传至 `rtx3090:/remote-home/tinghaoxia/True_XiaTinghao/wheels` 离线安装。
- **先查资源再跑任务**：启动任何训练、评估或大内存任务前，先执行（以当前目标服务器 `<host>` 为准，如 `dubhe` 或 `rtx3090`）：
  ```bash
  ssh -o BatchMode=yes <host> 'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader && free -h && df -h / ~'
  ```
- **合理选卡与显存评估**：优先选用空闲 GPU；若无完全空闲卡，只要某张卡的**剩余显存足以稳定容纳当前任务并留有安全余量**，也可直接使用，并通过 `CUDA_VISIBLE_DEVICES=<id>` 显式绑定，避免显存不足触发 OOM 或影响同卡已有任务。
- **训练速度优先意识（针对 EquiformerV2 / ABRefine 等重算子模型）**：
  - 大规模训练前先做 10-step 耗时 Profiling（拆解 DataLoader、构图、前/反向、Loss、DDP 同步开销）；
  - 优先采用向量化张量实现（严禁逐残基 Python 循环做 Kabsch）、长度分桶批处理（减少 DDP 长短链木桶效应）、合理 `max_neighbors`（如 20–32 而非盲目 64），并充分利用 H20 140 GiB 大显存增大 `per_gpu_batch_size`、减少不必要梯度重算。

---

## 4. 长时任务运行逻辑、上下文管理与容灾保留

### 4.1 远端后台运行与定时巡检
1. **后台化执行**：预计运行超过数分钟的训练/评估/数据处理任务，统一在服务器端后台启动（`nohup ... > ~/Code_Flow_matching/training_logs/<run>.log 2>&1 & echo $!`），禁止使用 `sleep` 空转阻塞。
2. **定时唤醒巡检**：使用 `schedule` 工具按合理间隔（通常 15–30 分钟）自动唤醒检查远端 PID、GPU 占用与日志尾部；任务结束或异常退出时自动读取日志/拉取汇总结果并推进下一步。

### 4.2 额度监测、主动休眠与刷新续跑
1. **阶段节点与巡检前检查额度**（零 token 消耗）：
   ```bash
   agy usage --json
   ```
   检查当前模型组 5 小时窗口的 `remaining_fraction` 与 `reset_time`。
2. **软阈值提前休眠（`< 0.10`，即剩余不足 10%）**：
   - 先完整落盘当前状态（见 4.4 节容灾保留协议）；
   - 按 `reset_time` 计算距刷新的秒数并增加 **180 秒缓冲**，调用 `schedule(DurationSeconds=...)` 预约自动唤醒，随即结束当前回合进入零消耗休眠；
   - 唤醒后先复查 `agy usage --json` 与 `ssh -O check dubhe`，确认正常后无缝续跑。
3. **挂机防休眠提示**：通宵或跨多轮等待运行长任务时，建议用户在本地终端保持 `caffeinate -di` 防止 macOS 自动休眠。

### 4.3 按阶段主动控制上下文膨胀
- **AI 侧自动瘦身（每步执行）**：
  - 将大范围代码搜索、长日志排查、多文件对比下沉给 `research` / `self` 子代理，主会话只接收精炼结论；
  - 远端长日志只读取关键摘要（如 `tail -n 30`、指标 `.tsv`），绝不将大段原始日志直接倾倒进对话；
  - 所有阶段成果、指标与下一步状态实时落盘至 `RNA_ABREFINE_PLAN.md`，减少对对话历史记忆的依赖。
- **阶段末主动提示压缩**：由于 `/compact` 属于用户侧斜杠命令（AI 无法直接代发），每完成一个 Phase（做完阶段 PPT 并提交 Git 后）或对话变长时，若需用户介入或遇到自然停顿点，应主动提醒用户输入 `/compact` 压缩上下文（或新开会话凭 `RNA_ABREFINE_PLAN.md` 无损续跑）。

### 4.4 异常终止与断点信息保留协议（Crash-Safe）
- **Write-Ahead（先写后跑）**：每次在服务器启动后台任务后，**立即**把任务 ID、Git commit、本地与远端路径、远端 PID、GPU ID、完整命令、日志路径与启动时间写入 `RNA_ABREFINE_PLAN.md` 第 6.3 节（断点快照区）。
- **任何终止前必留档**：无论因何种原因终止或暂停（OOM、NaN、脚本报错、SSH 断连、额度 `< 10%` 休眠、3 次自愈失败、外部中断前兆等），**第一时间**保留并落盘以下信息到 `RNA_ABREFINE_PLAN.md` 第 6.3 节（必要时同步写独立故障记录文件并在条件允许时提交 Git）：
  1. 终止原因与关键报错日志摘录（最后 50–100 行核心错误栈）；
  2. 当前远端进程是否仍在运行、最新保存的 checkpoint 绝对路径与已跑到的 epoch/step；
  3. 已完成的步骤清单与尚未完成的精确下一步续跑命令；
  4. 已排查/已排除的假设，避免恢复后重复踩坑。
