# Qwen3.8-27B TP4 黄区性能对照

## 本轮正式评测

`bash run-core.sh setup` 获取 `95a857a`。正式档使用新版 CLI 直接指定 Dual-View 和验候选上限。统一 K16、自然 EOS、greedy 与同四卡异步 MTP3。

| 工作负载 | 并发 | 验证 | Orthrus 路径 |
| --- | --- | --- | --- |
| DeepSpec 九集，4K | 1、4、8 | W16 | Device Loop、原生 C4 和 Draft BF16 |
| DeepSpec 低接受四集，4K | 1、4、8 | W8 | 同上，验证上限为 7 |
| DeepSpec 九集，4K | 16、32 | W8 | 窄 Dual-View、Draft BF16、主机提交 |
| SPEED-Bench 和 LongSWE，256K | 1、4、8 | W8 | Device Loop、Draft BF16、紧凑状态槽、静态 NZ |
| SPEED-Bench 和 LongSWE，256K | 16、32 | W8 | 窄 Dual-View、Draft BF16、主机提交、紧凑状态槽、静态 NZ |

`bash prepare-long.sh` 下载与校验长档原始文件，再用模型 tokenizer 冻结到 `$WORK/data/long-fixtures-wave2`。SPEED-Bench 取固定版本 8K、16K、32K、100K 下有公开正文的低熵和高熵，当前 mixed 多为占位，实际缺口见 sampling。LongSWE 取 32K、64K、128K、256K 的完整 text。每桶最多 32 条，跳过占位、重复 ID 及超过上下文预算的请求。长度以实际 token ID 数为准。

`RUN_DIR=/绝对路径 bash run-formal.sh deepspec full` 和 `RUN_DIR=/另一绝对路径 bash run-formal.sh long full` 分别运行两轮。可先将 full 换成 check，只校验配置。八卡分成两套 TP4，0123 跑 C1/C32，4567 跑 C4/C8/C16。低接受四集 W8/W16 各有同卡 MTP3 对照。各并发目录下有 summary.md、summary.csv、kv-plan.json 和 kv-effective.json。两组进度见顶层 0123-full.log 和 4567-full.log。沿用相同命令和 RUN_DIR 可续跑已写入的单元，续跑核对 head、fixture、容量计划和测量来源。

长档优先使用 532480 token，按 cohort 需求选 1048576。八路可放宽至 1056768。Dual-View 使用 1048576。每个 cell 按输入加输出上限逐请求分页后取最坏 cohort；样本或容量不够时两端跳过。vLLM 有容量指标时在计时前同样检查，测量后按实际 KV、排队、抢占、回退和显存证据复核。显存目标和准入预算采用各自后端的原生接口。

## 八卡隔离

`rerun-widths.sh` 自动启用 TP4_PARALLEL=1。手工并行启动两个计划时两边都要导出同一设置，共享 NPU_LOCK_DIR 和 BENCH_STATE。根据 npu-smi 的 PCI 地址和 sysfs NUMA 节点为卡组分配 CPU，奇数节点按物理核分配。若自动识别失败或需要手动指定亲和性，配对设置 TP4_CPUSET_0123 和 TP4_CPUSET_4567 指定两组不重叠的 CPU 列表。实际绑定写入 cpuset.txt。两组可同时启动或同时计时。任一组服务启动至健康检查通过期间，另一组不能开始计时。此保护不覆盖服务就绪后的延迟编译、外部作业或共享内存带宽。

JIT 缓存默认放在 $BENCH_STATE/jit 下，按 serving、PyPTO、Simpler、服务类型和图配置隔离，跨结果目录复用。可设置 PYPTO_CACHE_DIR 指定持久根目录。检查各臂的 *-jit-path.txt 和服务日志 JIT toolchain usable。工具链可用并不保证每张图命中缓存。

## 单组入口

`run-core.sh` 接受单独的卡组和并发，也可用于只跑五集短档（short）或长档的外部 fixture。原宽度复测脚本是历史入口。本轮正式矩阵使用 run-formal.sh。

### 准备与预检

```bash
cd /home/wangzili/qwen38-orthrus-after-training/online-speculation-tp4-bench/online-speculation/deploy/company-eval/tp4-deepspec
export WORK=/workspace/models/wangzili/orthrus-eval-work
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export NPU_DEVICES=0,1,2,3
export RUN_DIR="$WORK/results/tp4-core-$(date +%Y%m%d-%H%M%S)"
bash run-core.sh setup
CONCURRENCY=1,4,8,16,32 bash run-core.sh check short
```

`check` 读取当前四个 .pt，核对权重和镜像，准备输入并调用实际服务入口的 `--check-config`。此命令不会加载 NPU 模型或开始压测。使用 `bash run-core.sh` 时自动忽略历史的服务源码、已转换 head 和基线复用路径。相同输入权重按内容复用转换缓存。

### DeepSpec 核心五集

```bash
CONCURRENCY=1,8 bash run-core.sh smoke short
# 在确认短测通过后单独启动正式任务
CONCURRENCY=1,4,8,16,32 bash run-core.sh full short
```

短测仅 GSM8K、LiveCodeBench，各档一批，输出上限 32。正式任务为 GSM8K、MATH-500、HumanEval、LiveCodeBench、MT-Bench 各 64 题，上限 2048。结果位于 `$RUN_DIR/short-full/{c1-4-8,c16,c32}/`，每个目录包含 `summary.md`、`summary.csv`、`core-profile.json`、`pypto-config.json` 和逐题结果。短测不触发正式任务。不同卡组或不同长度输入清单请分别使用新目录。

### 完整评测的显存和并发核对

后续使用 `run-core.sh`，核心五集选 `short`，DeepSpec 九集选 `deepspec`。两者每组并发各用四张相同物理卡重测 MTP3 和 Orthrus。正在运行时不要在执行目录拉取新版本。

```bash
CONCURRENCY=1,4,8,16,32 bash run-core.sh check deepspec
CONCURRENCY=1,4,8,16,32 bash run-core.sh full deepspec
```

以上命令沿用前文的模型、head、卡号和新结果目录。九集沿用历史输入顺序，每集 64 题，AIME25 全 30 题。AIME25 的 C32 标为请求不足。短测不进入正式表。

- 统一每组物理卡、TP4、BF16、输入 token ID、最大序列数、上下文、最大输出、停止规则和前缀缓存策略。各框架保留原生内存管理及执行图预算，报告表示同卡部署性能。Dual-View 每步 1024，其他 PyPTO 配置及 vLLM 短档每步 2048、长档每步 4096。vLLM 显存利用率目标为 0.85，PyPTO 采用显式 KV 准入预算。两者的 GDN 与注意力缓存布局不同。
- `kv-plan.json` 对每个题集、每个并发将输入加输出上限后逐请求按 128 对齐，取最大的 C 项求和。长档分组执行按 fixture 选择 532480、1048576 或八路的 1056768。Dual-View 默认 1048576。超过当前最大预设时两端一起跳过该点，不降低并发或截断。此数值为本次配置范围，不代表硬件上限。
- PyPTO 从启动配置和指标取每卡注意力池字节数、可用页、进程累计峰值页数、分段容量回退及等待次数。vLLM 从 `cache_config_info` 读取实际注意力分页和混合 KV 容量，按该分页另算需求估计，记录分段抢占次数。提交的 128 不保证是 vLLM 最终页长。混合缓存估算仍需结合运行期计数解读。
- 两端都在计时外保存 `*-hbm-ready.json` 和 `*-hbm-end.json`，只记录本组物理卡的 npu-smi 整卡显存快照。它们无法代表进程峰值。每两秒采样服务端运行和排队数，短测或极短请求可能没有样本。服务端采样和客户端峰值分列，均不能证明全程满载。
- 查看各并发目录的 `summary.md`、`summary.csv`、`resource-status.txt`。预检 READY 仅表示计划可执行。正式表保留两端原始吞吐，只有通过资源核对的行才计算相对提升。关键容量或显存记录缺失、抢占、容量回退、等待 KV、显著并发不足等标为 REVIEW。PARTIAL 或 SKIPPED_KV 的缺口见 `kv-plan.json` 和 `kv-effective.json`。自然结束时输出可能不同，仍须核对输出长度和触顶数。

### 长输入接口

使用 prepare-long.sh 制备的 fixture，也可用 CORE_FIXTURE 指定独立 Token ID 清单。长档上下文为 262144，SPEED-Bench 输出上限 2048，LongSWE-Bench 为 4096。任何容量不足的并发与长度组合在两端都跳过。

## 历史三组复测

三个服务依次复用同四张 A2。同一计划的 PyPTO AR 和 Orthrus K16 使用同一个发布提交（历史 DeepSpec 配对组 5037927，Blueprint 走 CORE_SOURCE_REV），vLLM-Ascend 使用锁定的 A2 镜像和原生 MTP3。Orthrus 在整轮评测使用同一份冻结 head。启动时对 HEAD_PT 的四个 .pt 按内容计算 SHA-256，转换缓存按内容选取。结果保存训练 step、四个源文件哈希、转换后的 head 哈希、源码、模型、镜像及物理卡。

## 历史实验计划

DeepSpec 保留九个公开题集的自然结束和逐题等长对照。AR、vLLM MTP3 和完整 K16 验证三组同题、greedy、并发 1／4／8，使用 4,096 总上下文和 2,048 输出上限。等长组使用串行 AR 实际输出长度，并逐题检查输出 token 数。

DeepSpec C8 默认加测同一份 K16 head 的物理 M64 verifier。八路起草继续使用 K16，送验前最多保留 7 个候选，八条请求、每条 8 个物理行；不足五条活跃请求时用原有较窄批次路由。两档使用同一份 AR 和 MTP3 基线。在各自的自然结束和等长报告中，记录八路接受超过 7 个候选的请求轮次、沿全宽组同一锚点估算的截短损失、M64 调用数、相对吞吐及输出差异。M64 只适用于锁定的 native 4K 图，Blueprint 仍使用其独立配置。

短测会检查两个 Orthrus 档的实际路由和端到端输出，正式请求均使用 head 的真实起草候选。M64 从评测仓中的 PyPTO 源码按锁定工具链编译。同一个 DeepSpec 计划的短测、自然结束和等长阶段共享 JIT 缓存。将 `DEEPSPEC_M64=0` 写入新计划可单跑完整 K16。

Blueprint 使用 CORE_SOURCE_REV 的 K16 配置并开启长档词表融合。旧版 DeepSpec 自然结束与等长配对复测仍单独锁定 `5037927`，新版本核心评测走 `run-core.sh`。组合计划在 serving-revision 记录两份提交。

Blueprint 锁定 `d7bb51f`。固定档直接由 AIPerf 生成 `coding` 语料，通过 Chat SSE 发送，保留仓库的 seed、输入输出长度、请求数和顺序。三组都用 greedy、关闭 thinking、忽略 EOS，返回实际 prompt、completion 及缓存 token 计数。同一档用同四张物理卡和同一基模，重新启动各个服务。先过一条 Chat SSE 预检，然后执行下列阶段。

| 阶段 | 输入 token | 输出上限 | 并发 | 每臂每档正式请求 | 本次状态 |
| --- | ---: | ---: | --- | ---: | --- |
| 短档单请求 | 128、256、512、1,024 | 64 | C1 | 4 | 运行 |
| 短档多请求 | 256、512、1,024 | 128 | C4 | 8 | 运行 |
| 低负载长档 | 8,192 | 1,024 | C16 | 32 | 运行，Dual-View |
| 普通负载长档 | 32,768 | 1,024 | C32 | 64 | 运行，Dual-View |
| AgentX 多轮轨迹 | 从官方完整 Weka 轨迹按 262,144 上下文筛选 | 由轨迹给定 | C1／C4／C8 会话树 | 每档 1,800 秒正式窗口 | 运行 |
| 冷长 Prefill | 131,072 | 1 | 继承 AgentX | 8／32／64 | 运行，服务端前缀缓存关闭 |
| 冷长 Prefill | 524,288 | 1 | 继承 AgentX | 8／32／64 | 跳过，超出 262,144 上下文 |
| 热前缀 | 65,536 + 1,024 | 256 | 继承 AgentX | 8／32／64 | 运行，按官方参数预热 1 条并核对正式请求的缓存命中 |
| 热前缀 | 262,144 + 2,048 | 256 | 继承 AgentX | 8／32／64 | 跳过，超出 262,144 上下文 |
| Decode 边界 | 32,768、131,072 | 各配 128、4,096 | 继承 AgentX | 8／32／64 | 运行 |

AgentX 首次下载约 1.85 GB 原始公开轨迹。客户端使用官方 `inferencex-agentx-mvp` 场景、缓存隔离方式、默认预热和排空，每臂每档正式窗口 30 分钟。若数据文件传输遇到代理证书错误，准备脚本会仅对固定版本的公开 JSONL 重取并核对 SHA-256，随后断网验证缓存可读。

`blueprint-plan.json` 保存完整矩阵、跳过原因与执行合同。固定短档及 C16、C32 长档通过有效性检查后进入 AgentX。AgentX 通过有效性检查后再跑三个专项。正式窗口以外还有模型准备、预热和收尾。由于尚未约定性能达标阈值，结果标记为 exploratory。

[Blueprint 固定长度与默认命令](https://github.com/co-agent-serving/serving-blueprint/blob/d7bb51fb2843921db2b48702cfaa9ce08bfc1dfe/validation/performance/serving-benchmark/fixed-profile.md) · [Blueprint AgentX 轨迹规范](https://github.com/co-agent-serving/serving-blueprint/blob/d7bb51fb2843921db2b48702cfaa9ce08bfc1dfe/validation/performance/serving-benchmark/agentx-trace.md) · [AgentX 数据版本](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729)

## 准备

进入现有个人仓的评测目录，更新分支后使用已有 HTTPS PAT。模型、权重、大缓存和结果放在 /workspace/models/wangzili。DeepSpec 默认复用 orthrus-eval-work/data 下的九份 JSONL，宿主机核对 SHA-256 后才启动服务。缺文件时从同一公开版本补齐。

```bash
cd /home/wangzili/qwen38-orthrus-after-training/online-speculation-tp4-bench/online-speculation/deploy/company-eval/tp4-deepspec
export WORK=/workspace/models/wangzili/orthrus-eval-work
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export NPU_DEVICES=4,5,6,7
export PIP_INDEX_URL=https://pypi.org/simple
bash setup.sh
bash run-core.sh setup
bash setup-aiperf.sh
```

setup.sh 按提交分别保存 serving checkout，并校验和复用兼容的运行时镜像，只有镜像缺失时才构建。setup-aiperf.sh 通过 host network 将 agentx-harness 1.0.7 和 Transformers 5.24.1 装入独立环境，并在断网容器里预先验证实际 tokenizer。服务运行时也使用 host network，四卡探针会核对 PyPTO 容器映射后的设备。256K 配置的 PyPTO 容器使用 96 GiB 共享内存上限，为 KV 初始化上传留出空间。启动前确认 NPU_DEVICES 对应四张空闲物理卡。

## 运行

```bash
export RUN_DIR="$WORK/results/tp4-deepspec-blueprint-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
nohup bash run-plan.sh all >"$RUN_DIR/driver.log" 2>&1 </dev/null &
printf 'PID %s\n结果目录 %s\n' "$!" "$RUN_DIR"
```

all 依次执行 DeepSpec 和 Blueprint。单独运行 Blueprint 时设置 `BENCH_PLAN=blueprint`。如需先验证三条 Chat 服务链路，执行 `bash run-plan.sh smoke`，再用同一个 RUN_DIR 执行 `bash run-plan.sh all`。阶段和目录写入顶层 status.tsv。以同一提交、权重和合同重试时会跳过已通过的阶段，新的尝试目录也写入 status.tsv。旧版 Blueprint 结果使用独立目录保留。

只更新 Orthrus 时，可将 `DEEPSPEC_BASELINE_RUN` 指向旧 DeepSpec 计划目录或该目录下的 `driver.log`，并设置新 `RUN_DIR`。自然结束阶段读取旧 `deepspec-short-full` 的逐题 AR 和 MTP3 JSON。原阶段即使还没完成 Orthrus，只要所选并发的基线齐全，就可以复用。脚本校验题目、模型文件标识、卡序、主机及 vLLM 镜像。等长阶段沿用自然结束的逐题 AR 长度，运行两档新 Orthrus。只有缺少可比的等长 MTP3 数据时，才补跑等长 MTP3。各阶段的 `baseline-reuse.json` 记录来源。只跑正式 DeepSpec 可执行 `BENCH_PLAN=deepspec bash run-plan.sh full`。

八卡空闲时可分别运行两套 TP4，模型和数据缓存共用。每套使用独立 RUN_DIR，启动器默认各阶段自动选择端口。三组服务在各自的四张卡上依次运行。并行成绩会受到同机负载影响，报告时记录另一套压测同时运行。

```bash
export TP4_PARALLEL=1
ROOT="$WORK/results/tp4-parallel-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT/deepspec" "$ROOT/blueprint"
BENCH_PLAN=deepspec NPU_DEVICES=4,5,6,7 PORT=auto RUN_DIR="$ROOT/deepspec" \
  nohup bash run-plan.sh all >"$ROOT/deepspec/driver.log" 2>&1 </dev/null &
BENCH_PLAN=blueprint NPU_DEVICES=0,1,2,3 PORT=auto RUN_DIR="$ROOT/blueprint" \
  nohup bash run-plan.sh all >"$ROOT/blueprint/driver.log" 2>&1 </dev/null &
```

DeepSpec 自然结束和等长实验各有 summary.md、summary.csv 和逐题 JSON，分别位于 deepspec-short-full 和 deepspec-matched-full。等长实验记录串行 AR 参考报告的哈希，并单列同题的自然结束 AR 吞吐。CSV 同时记录自然结束 AR 与等长目标的逐题长度差异数。已有结果可用 `python3 bench.py report --output <等长结果目录> --length-reference <自然结束结果目录> --concurrency 1,4,8 --include-m64` 重新汇总。Blueprint 的 summary.json、各臂 AIPerf JSON/CSV、逐请求记录及计数器快照位于各自的 blueprint-* 目录。AgentX 的 summary.json 位于 agentx-trace-full。跨后端的 DeepSpec 输出长度、token 和文本差异保留在报告中。

For a **diagnostic-only** C1 W8 container run, set `TP4_DISPATCH_TRACE=1` on
the individual `run.sh` invocation with `CORE_SUITE=w8 CONCURRENCY=1 ARM=orthrus`.
Use a new output directory. The wrapper records host graph submissions and
per-worker chip submissions in `pypto-work/dispatch-*.log`. These are host
ordinals, not device completion events. Compare the last graph pair and rank
counts with the first AICPU error. No prompts or tensor contents are logged.
Tracing changes timing and adds a diagnostic tag to the launch identity.

Use `RUN_DIR=... bash diagnose-383.sh old` for the incident on node7. The
script reuses the original frozen 64-row fixture, validates the converted
head digest and original W8 configuration, and sends only the first 13
LiveCodeBench requests after two warm-ups. `off` disables task argument
caching with the same revision, and `new` selects the current core pin.
Only the diagnostic accepts the old launch schema. Each run needs a new
directory. Only use cards 0–3 when idle. Keep timed workloads off the host
during cold builds if measuring performance.

`bash run-long-w16.sh <4567/longswe-full-w8/c1-4-8>` 复测 LongSWE 试测的 W16。先在新代码执行 `bash run-core.sh setup`，然后用新 RUN_DIR。只启动 Orthrus。脚本检查旧 fixture、head、主机、卡号、绑核、MTP 镜像、启动配置和资源计划，保留原始 MTP3 JSON。

SPEED-Bench 的 W16 入口为 `bash run-long-w16.sh <0123/speed-full-w8/c1-4-8> speed`。从该 W8 阶段读取全部四个分桶的原始 fixture，使用 0–3 卡和 C1/C4/C8。LongSWE 仍使用默认参数与 4–7 卡。

### 八卡通宵矩阵

两条命令使用同一个 `RUN_DIR`。分别执行 `bash run-overnight.sh deep` 和
`bash run-overnight.sh long`。每组使用固定卡号、CPU 绑定、独立日志和阶段目录。
重用同一个目录可从已完成阶段与已落盘测点续跑。
`python3 overnight-summary.py "$RUN_DIR"` 输出吞吐、接受数、延迟和跳过原因。
ITL 使用可见 SSE chunk 的间隔，并按后续 chunk 里的 token 数归一。
