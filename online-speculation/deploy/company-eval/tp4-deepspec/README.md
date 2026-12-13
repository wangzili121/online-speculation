# Qwen3.8-27B TP4 黄区性能对照

三个服务依次复用同四张 A2。PyPTO AR 和 Orthrus K16 使用同一个发布提交 81e1ffc，vLLM-Ascend 使用锁定的 A2 镜像和原生 MTP3。Orthrus 在整轮评测使用同一份冻结 head。启动时对 HEAD_PT 的四个 .pt 按内容计算 SHA-256，转换缓存按内容选取。结果保存训练 step、四个源文件哈希、转换后的 head 哈希、源码、模型、镜像及物理卡。

| 套件 | 正式请求 | 并发 | 输出和计时 |
| --- | --- | --- | --- |
| DeepSpec 自然结束 | 九个公开题集，各最多 64 道，固定种子与官方顺序。AIME25 最多 30 道 | 1、4、8 | 4K 总上下文，最多 2,048 新 token，自然 EOS，含 prefill 的端到端 SSE |
| DeepSpec 等长 | 同一批逐题输入和串行 AR 的实际输出长度 | 1、4、8 | 三组忽略 EOS，逐题验证输出 token 数 |
| Blueprint 短档 | 128/256/512/1024 输入扫描，C1 和 C4 按 Blueprint 的基本形状，512/1024 补 C8 | 1、4、8 | 固定输入 token ID，C1 输出 64，其余输出 128，AIPerf |
| Blueprint 长档 | 8,192 和 32,768 输入，每档至少两波请求 | 1、4、8 | 输出固定 1,024，前缀缓存关 |
| Blueprint 冷长 Prefill | 131,072 输入 | 1、4、8 | 输出 1，前缀缓存关 |
| Blueprint 热前缀 | 65,536 + 1,024 和 258,048 + 2,048 | 1、4、8 | 先用独立请求种入前缀，输出 256，以服务端实际命中校验 |
| Blueprint Decode 边界 | 32,768、131,072 输入，各配短、长输出 | 1、4、8 | 输出 128 或 4,096，前缀缓存关 |
| Blueprint AgentX | SemiAnalysis 2026-06-21 Weka 256K 公共轨迹，393 个根会话 | 1、4、8 个活跃会话树 | Chat SSE，保留请求依赖和等待，每臂每档正式窗口 900 秒 |

4K 的 Orthrus 按发布实测配置启用中等长度双路 prefill 和 FFN 权重分块，每卡约多用 5.31 GiB。长档沿用 256K 的 AR 对齐路线。固定长度档使用确定性的合成代码 token，由 AIPerf 计时。除热前缀的独立种入外，各档先跑一波预热。所有正式诊断继承 AgentX 的并发档位，默认每档至少两波且至少四条正式请求。服务本身最多同时执行八个请求，因此本轮最高 C8。长输入的客户端并发高于共享 KV 允许的活跃数时会排队，报告按端到端记录。

Orthrus 长档开启八路起草和验证的只读 GDN，并复用词表投影。三组长档的最大上下文均为 262,144，PyPTO 共享准入预算也是 262,144 token。冷 Prefill 采用可容纳的 131,072 档。热前缀的高档将前缀调整为 258,048，给增量和输出留出余量。真实题集使用 DeepSpec 公开题源和 2,048 输出预算，三组统一 greedy 和 non-thinking。

AgentX 首次自动下载约 570 MB 原始轨迹并缓存。若数据文件传输遇到代理证书错误，准备脚本会仅对固定版本的公开 JSONL 重取并核对 SHA-256，随后断网验证缓存可读。评测各臂离线读取已核对的同一版本，按 262,144 上下文筛选，使用统一种子、greedy 和忽略 EOS。PyPTO AgentX 单独加载 Chat API 的 ignore_eos 参数透传补丁。正式窗口之外另有模型启动、轨迹准备、预热和收尾。提交有效性由 AIPerf 判断，结果保存错误、取消、上下文溢出、命中率和逐请求记录。会话树并发和 NPU 活跃请求数属于不同计量。

[DeepSpec 原始设置](https://arxiv.org/html/2607.05147v1#S4.SS1) · [Serving Blueprint 工作流](https://github.com/co-agent-serving/serving-blueprint/blob/5d28dc7e5252eb68d1f99378d14fb3ee9bb269e8/workflows/serving-benchmark.md) · [AgentX 轨迹版本](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/tree/8fecd2fc56694469f758f0afbbb6335ad3043740)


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
bash setup-aiperf.sh
```

setup.sh 按提交分别保存 serving checkout，并校验和复用兼容的运行时镜像，只有镜像缺失时才构建。setup-aiperf.sh 通过 host network 将 agentx-harness 1.0.7 和 Transformers 5.24.1 装入独立环境，并在断网容器里预先验证实际 tokenizer。服务运行时也使用 host network，四卡探针会核对 PyPTO 容器映射后的设备。256K 配置的 PyPTO 容器使用 32 GiB 共享内存上限，为 KV 初始化上传留出空间。启动前确认 NPU_DEVICES 对应四张空闲物理卡。

## 运行

```bash
export RUN_DIR="$WORK/results/tp4-deepspec-blueprint-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
nohup bash run-plan.sh all >"$RUN_DIR/driver.log" 2>&1 </dev/null &
printf 'PID %s\n结果目录 %s\n' "$!" "$RUN_DIR"
```

all 先做 DeepSpec 和短 Blueprint 的 C1/C8 功能预检，再依次执行正式 DeepSpec、固定长度矩阵和专项诊断。AgentX 先过 C1 探索短测，再进入三档正式窗口。已有 DeepSpec 和短／长固定长度结果时，可在新目录用 extended 只补专项诊断和 AgentX。每个阶段的结果目录和状态写入顶层 status.tsv，独立阶段失败后其余阶段继续。使用同一个 RUN_DIR、相同 serving 提交和原权重重跑该计划会跳过已通过的阶段，新的尝试目录也写入 status.tsv。

八卡空闲时可分别运行两套 TP4，模型和数据缓存共用。每套使用独立 RUN_DIR，启动器默认各阶段自动选择端口。三组服务在各自的四张卡上依次运行。并行成绩会受到同机负载影响，报告时记录另一套压测同时运行。

```bash
ROOT="$WORK/results/tp4-parallel-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT/deepspec" "$ROOT/blueprint"
BENCH_PLAN=deepspec NPU_DEVICES=4,5,6,7 PORT=auto RUN_DIR="$ROOT/deepspec" \
  nohup bash run-plan.sh all >"$ROOT/deepspec/driver.log" 2>&1 </dev/null &
BENCH_PLAN=blueprint NPU_DEVICES=0,1,2,3 PORT=auto RUN_DIR="$ROOT/blueprint" \
  nohup bash run-plan.sh all >"$ROOT/blueprint/driver.log" 2>&1 </dev/null &
```

DeepSpec 自然结束和等长实验各有 summary.md、summary.csv 和逐题 JSON，分别位于 deepspec-short-full 和 deepspec-matched-full。等长实验记录串行 AR 参考报告的哈希。Blueprint 的 summary.json、各臂 AIPerf JSON/CSV、逐请求记录及计数器快照位于各自的 blueprint-* 目录。AgentX 的 summary.json 位于 agentx-trace-full。跨后端的 DeepSpec 输出长度、token 和文本差异保留在报告中。
