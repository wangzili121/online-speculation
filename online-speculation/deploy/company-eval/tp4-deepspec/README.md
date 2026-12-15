# Qwen3.8-27B TP4 黄区性能对照

## Wave 2 长上下文

先用 `bash run-core.sh setup` 获取 `ea49e5f`。所有配置在挂载前写入各阶段的 core-k16.env，服务启动前读取上游 `--check-config` 的 pypto-config.json 核对实际值。配置通过只代表启动参数一致，实机需核对路由计数、显存、实际并发和吞吐。

| 256K 场景 | 验证行数 | 设备执行 | 草稿通信 | 每路状态槽 |
| --- | ---: | --- | --- | ---: |
| C1、C4、C8 默认 | 8 | Device Loop | BF16 | 9 |
| SPEED-Bench、LongSWE C1、C4、C8 对照 | 16 | Device Loop | FP32 | 17 |
| C16、C32 | 8 | Dual-View + Dual Device | FP32 | 9 |

长档均启用静态 NZ 与发布重叠。Dual-View 禁止 W16。Warm 和 AgentX 开缓存时，Dual Prefix 要求 512 token 分块、1,048,576 token 准入、16 页水位和 16 个 LRU 条目。Blueprint 按原场景执行，默认 AgentX 和专项为 C1/C4/C8。如另测 C16 或 C32，请各用新目录单独设置 CONCURRENCY。并发为客户端上限，C32 × (32768+1024) 超过 1M，可能排队，不能标作 32 路全驻留。

SPEED-Bench、LongSWE 使用分词冻结后的 CORE_FIXTURE。默认 LONG_VERIFY_WIDTH=8，另测 W16 时指定 `LONG_VERIFY_WIDTH=16 CONCURRENCY=1,4,8`。结果目录按 w8、w16 分开。W16 同时改变通信精度和状态槽数，收益包含这两项影响。

需要排查任务参数缓存时，单独在新结果目录设置 `PYPTO_ORTHRUS_CACHE_TASK_ARGS=0`。脚本在上游 profile 的赋值之后写入诊断覆盖，并校验实际值。Dual-View 始终关闭该缓存。此开关未证实可以修复 C1 故障。

## 八卡隔离

`rerun-widths.sh` 自动启用 TP4_PARALLEL=1。手工并行启动两个计划时两边都要导出同一设置，共享 NPU_LOCK_DIR 和 BENCH_STATE。根据 npu-smi 的 PCI 地址和 sysfs NUMA 节点为卡组分配 CPU，奇数节点按物理核分配。若自动识别失败或需要手动指定亲和性，配对设置 TP4_CPUSET_0123 和 TP4_CPUSET_4567 指定两组不重叠的 CPU 列表。实际绑定写入 cpuset.txt。两组可同时启动或同时计时。任一组服务启动至健康检查通过期间，另一组不能开始计时。此保护不覆盖服务就绪后的延迟编译、外部作业或共享内存带宽。

JIT 缓存默认放在 $BENCH_STATE/jit 下，按 serving、PyPTO、Simpler、服务类型和图配置隔离，跨结果目录复用。可设置 PYPTO_CACHE_DIR 指定持久根目录。检查各臂的 *-jit-path.txt 和服务日志 JIT toolchain usable。工具链可用并不保证每张图命中缓存。

## 八卡 DeepSpec 验证宽度复测

先执行 `python3 prepare.py --data /workspace/models/wangzili/orthrus-eval-work/data --sources-only` 和 `bash run-core.sh setup`。指定全新的绝对路径 `RUN_DIR` 后，执行 `bash rerun-widths.sh check` 核对配置，`bash rerun-widths.sh full` 独立跑完本轮，按需用 `smoke` 先验证 LiveCodeBench 一个请求批次。不要在同一机器同时开启其他占卡任务。

- 卡 0–3 跑 C1 和 C32，卡 4–7 跑 C4、C8 和 C16。同一并发在同一组卡上串行比较 MTP3、W8、W16。每个测试点只测一次 MTP3，文件在 w8/mtp3 下。两组使用独立 CPU 集合和同一套启动锁。两组共用主机，接近打平的结果建议独占主机复核。
- LiveCodeBench、MT-Bench、Alpaca、Arena-Hard-v2 每组 64 题，另测 AIME25 全部 30 题。C32 为客户端并发上限，AIME25 最多 30 条在途。总计 4290 条计时请求，4K 窗口，2048 输出上限，自然 EOS，不跑 AR。
- 两档共用同一 K16 起草头，验证上限含锚点，分别为 7 和 15 个候选。C16 的 W8 用融合 Dual-View，单步预算 1024，W16 用分组执行，单步 2048。其余并发单步均为 2048。vLLM 使用 2048 和 0.85 显存利用率。两端关闭前缀缓存，均请求 128 token 分页，vLLM 可能自动调整，按并发档共用 8、16 或 32 个活跃槽上限。PyPTO 按每槽 4096 token 配置准入预算。
- `$RUN_DIR/full/status.tsv`、`cards-0123.log` 和 `cards-4567.log` 记录进度。跑完读取 `$RUN_DIR/full/summary.md` 和 `results.csv`。CSV 中的抢占、缓存容量或 ID 差异留空表示没有记录。检查客户端峰值、抢占、容量回退、逐题长度和 ID 差异后再解释吞吐。C16 对比包含执行图差异。
- 长上下文题源独立使用 `bash download-long.sh`。从固定版本下载 SPEED-Bench Throughput 8K/16K/32K/100K 和 LongSWE_Bench.zip，核对大小和 SHA256 后放在 `$WORK/data/long`。可指定 LONG_DATA_DIR 和 HTTPS 镜像 HF_ENDPOINT。已校验文件会跳过。这里只预取原始文件，长档还需按实验计划取样和分词。

## 核心组入口

黄区新一轮用 `bash run-core.sh`。旧的 `run-plan.sh` 保留下面的三组复测和 Blueprint 设置。核心组只跑同四卡的异步 vLLM-Ascend MTP3 和 PyPTO Orthrus。两端使用相同的输入 token ID 和输出上限，greedy、自然 EOS、关闭前缀缓存、流式连续补位，每点一轮。每个并发组重新启动两端，吞吐计入 prefill，排除启动和预热。

锁定个人 fork 的 `ea49e5f`。物理起草宽度均为 K16。当前选型依据是黄区之前完整验证的收益和白区已发布的执行图能力。尚未在黄区逐档比较新配置的吞吐。

| 输入场景 | 客户端并发 | 活跃槽 | 每轮最多验证候选 | PyPTO 路径 | MTP3 最大捕获行数 |
| --- | --- | ---: | ---: | --- | ---: |
| 4K | 1、4、8 | 8 | 15 | 原生小批及分组 | 32 |
| 4K | 16 | 16 | 7 | Dual-View | 64 |
| 4K | 32 | 32 | 15 | 八路分组 | 128 |
| 256K | 1、4、8 | 8 | 7 | 分组、滚动 KV | 32 |
| 256K | 16、32 | 16、32 分别启动 | 7 | Dual-View、滚动 KV | 64、128 |

4K 非 Dual-View 在结果目录复制发布配置，覆盖候选上限为 15，关闭紧凑 M64 验证和 C4 补齐。容器只读挂载配置，保留原版算子和服务源码。4K C32 不启用未验收的 Dual-View。各档启用 draft Split-KV。启动前检查模型、head、内存预算和实际启动配置，运行时核对验证上限和 Dual-View 状态。结果 JSON 与 CSV 记录实际触发的融合波次数 `dual_view_waves`，为零时不能归因于融合加速。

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

后续使用 `run-core.sh`，核心五集选 `short`，DeepSpec 九集选 `deepspec`。两者每组并发各用四张相同物理卡重测 MTP3 和 Orthrus。旧的 `rerun-widths.sh` 五集对照保持原配置。正在运行时不要在执行目录拉取新版本。

```bash
CONCURRENCY=1,4,8,16,32 bash run-core.sh check deepspec
CONCURRENCY=1,4,8,16,32 bash run-core.sh full deepspec
```

以上命令沿用前文的模型、head、卡号和新结果目录。九集沿用历史输入顺序，每集 64 题，AIME25 全 30 题。AIME25 的 C32 标为请求不足。短测不进入正式表。

- 统一每组物理卡、TP4、BF16、输入 token ID、最大序列数、上下文、最大输出、停止规则和前缀缓存策略。各框架保留原生内存管理及执行图预算，报告表示同卡部署性能。Dual-View 每步 1024，其他 PyPTO 配置及 vLLM 短档每步 2048、长档每步 4096。vLLM 显存利用率目标为 0.85，PyPTO 采用显式 KV 准入预算。两者的 GDN 与注意力缓存布局不同。
- `kv-plan.json` 对每个题集、每个并发将输入加输出上限后逐请求按 128 对齐，取最大的 C 项求和。长档分组执行优先用 524288，SPEED 的紧凑池不够时升到 1048576，LongSWE 和 Dual-View 默认 1048576。超过当前最大预设时两端一起跳过该点，不降低并发或截断。此数值为本次配置范围，不代表硬件上限。
- PyPTO 从启动配置和指标取每卡注意力池字节数、可用页、进程累计峰值页数、分段容量回退及等待次数。vLLM 从 `cache_config_info` 读取实际注意力分页和混合 KV 容量，按该分页另算需求估计，记录分段抢占次数。提交的 128 不保证是 vLLM 最终页长。混合缓存估算仍需结合运行期计数解读。
- 两端都在计时外保存 `*-hbm-ready.json` 和 `*-hbm-end.json`，只记录本组物理卡的 npu-smi 整卡显存快照。它们无法代表进程峰值。每两秒采样服务端运行和排队数，短测或极短请求可能没有样本。服务端采样和客户端峰值分列，均不能证明全程满载。
- 查看各并发目录的 `summary.md`、`summary.csv`、`resource-status.txt`。预检 READY 仅表示计划可执行。正式表保留两端原始吞吐，只有通过资源核对的行才计算相对提升。关键容量或显存记录缺失、抢占、容量回退、等待 KV、显著并发不足等标为 REVIEW。PARTIAL 或 SKIPPED_KV 的缺口见 `kv-plan.json`。自然结束时输出可能不同，仍须核对输出长度和触顶数。

### 长输入接口

`speed` 与 `longswe` 使用外部冻结的 token 化清单，通过 `CORE_FIXTURE` 传入 JSON 路径，并显式设置 `CONCURRENCY`。同一清单只放同一长度组的任务。需按 DeepSpec 的字段提供 `suite`、`revision`、`source_sha256`、`context`、`max_tokens`、`model_files`（含 tokenizer.json）、`eos` 和 `rows`（类别名映射到含 id 与 tokens 的请求列表）。上下文 262144，SPEED-Bench 输出上限 2048，LongSWE-Bench 上限 4096。核心组 LongSWE 用 C1/4，完整评测允许 C1/4/8/16/32，按实际容量逐档筛选。此入口不负责下载或抽样这两套外部数据。

## 历史三组复测

三个服务依次复用同四张 A2。同一计划的 PyPTO AR 和 Orthrus K16 使用同一个发布提交（历史 DeepSpec 配对组 5037927，Blueprint ea49e5f），vLLM-Ascend 使用锁定的 A2 镜像和原生 MTP3。Orthrus 在整轮评测使用同一份冻结 head。启动时对 HEAD_PT 的四个 .pt 按内容计算 SHA-256，转换缓存按内容选取。结果保存训练 step、四个源文件哈希、转换后的 head 哈希、源码、模型、镜像及物理卡。

## 历史实验计划

DeepSpec 保留九个公开题集的自然结束和逐题等长对照。AR、vLLM MTP3 和完整 K16 验证三组同题、greedy、并发 1／4／8，使用 4,096 总上下文和 2,048 输出上限。等长组使用串行 AR 实际输出长度，并逐题检查输出 token 数。

DeepSpec C8 默认加测同一份 K16 head 的物理 M64 verifier。八路起草继续使用 K16，送验前最多保留 7 个候选，八条请求、每条 8 个物理行；不足五条活跃请求时用原有较窄批次路由。两档使用同一份 AR 和 MTP3 基线。在各自的自然结束和等长报告中，记录八路接受超过 7 个候选的请求轮次、沿全宽组同一锚点估算的截短损失、M64 调用数、相对吞吐及输出差异。M64 只适用于锁定的 native 4K 图，Blueprint 仍使用其独立配置。

短测会检查两个 Orthrus 档的实际路由和端到端输出，正式请求均使用 head 的真实起草候选。M64 从评测仓中的 PyPTO 源码按锁定工具链编译。同一个 DeepSpec 计划的短测、自然结束和等长阶段共享 JIT 缓存。将 `DEEPSPEC_M64=0` 写入新计划可单跑完整 K16。

Blueprint 使用 `ea49e5f` 的 K16 配置并开启长档词表融合。旧版 DeepSpec 自然结束与等长配对复测仍单独锁定 `5037927`，新版本核心评测走 `run-core.sh`。组合计划在 serving-revision 记录两份提交。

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
