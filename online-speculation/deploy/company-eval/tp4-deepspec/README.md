# Qwen3.8-27B TP4 黄区性能对照

三个服务依次复用同四张 A2。PyPTO AR 和 Orthrus K16 使用同一个发布提交，vLLM-Ascend 使用锁定的 A2 镜像和原生 MTP3。Orthrus 在整轮评测使用同一份冻结 head。启动时对 HEAD_PT 的四个 .pt 按内容计算 SHA-256，转换缓存按内容选取。结果保存训练 step、四个源文件哈希、转换后的 head 哈希、源码、模型、镜像及物理卡。

| 套件 | 正式请求 | 并发 | 输出和计时 |
| --- | --- | --- | --- |
| DeepSpec | 九个公开题集，各最多 64 道，固定种子与官方顺序。AIME25 最多 30 道 | 1、2、4、8 | 4K 总上下文，最多 2,048 新 token，自然 EOS，含 prefill 的端到端 SSE |
| Blueprint 短档 | 128/256/512/1024 输入扫描，C1 和 C4 按 Blueprint 的基本形状，512/1024 补 C2/C8 | 1、2、4、8 | 固定输入 token ID，C1 输出 64，其余输出 128，AIPerf |
| Blueprint 长档 | 8,192 和 32,768 输入，每档至少两波请求 | 1、2、4、8 | 输出固定 1,024，AIPerf，配置最大 262,144，PyPTO 共享 KV 准入预算 262,144 |

Blueprint 固定长度使用同一确定性代码 token 流，warmup 先执行一波，关闭前缀缓存。32K 的 C8 在 PyPTO 会触及共享 KV 准入限制，分析时应同时检查排队和延迟。这轮对 DSpark 采用公开题源、采样上限、non-thinking 和 2,048 输出预算，三组统一 greedy。DeepSpec 输出上限与输入共同纳入 4K，超预算请求 ID 写到 fixture。可设 `DATASET_LIMIT=0` 跑所有符合条件的官方抽样题。两个套件各测一轮。Blueprint 后续的 AgentX 多轮轨迹、热前缀与客户端 C16/C32 排队档单独验收。

[DeepSpec 原始设置](https://arxiv.org/html/2607.05147v1#S4.SS1) · [Serving Blueprint 固定长度协议](https://github.com/co-agent-serving/serving-blueprint/blob/5d28dc7e5252eb68d1f99378d14fb3ee9bb269e8/references/serving-benchmark/fixed-profile.md)

## 准备

进入现有个人仓的评测目录，更新分支后使用已有 HTTPS PAT。模型、权重、大缓存和结果放在 /workspace/models/wangzili。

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

setup.sh 校验和复用兼容的运行时镜像，只有镜像缺失时才构建。setup-aiperf.sh 通过 host network 安装 agentx-harness 1.0.7，在可写缓存中保存客户端，并预置离线 tokenizer。服务运行时也使用 host network，四卡探针会核对 PyPTO 容器映射后的设备。启动前确认 NPU_DEVICES 对应四张空闲物理卡。

## 运行

```bash
export RUN_DIR="$WORK/results/tp4-deepspec-blueprint-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
nohup bash run-plan.sh all >"$RUN_DIR/driver.log" 2>&1 </dev/null &
printf 'PID %s\n结果目录 %s\n' "$!" "$RUN_DIR"
```

all 先做 DeepSpec 和短 Blueprint 的 C1/C8 功能预检，通过后才启动正式两套评测。也可传 smoke 或 full。可用 RUN_BLUEPRINT_LONG=0 单独略过长档。Blueprint 独立运行时请用新结果目录。DeepSpec 可用同配置及同结果目录重跑，从已记录数据集／并发单元续测。

DeepSpec 的 summary.md、summary.csv 和逐题 JSON 位于 deepspec-short-full。Blueprint 的 summary.json、各臂 AIPerf JSON/CSV、逐请求记录及计数器快照位于 blueprint-short-full 和 blueprint-long-full。跨后端的 DeepSpec 输出长度、token 和文本差异保留在报告中。Blueprint 使用固定输出并检查三臂的实际 token 数和请求成功数。
