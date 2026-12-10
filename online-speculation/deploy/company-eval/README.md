# Qwen3.8-27B Orthrus 内网评测

在 Ascend A2 ARM64 上，从公网 CANN 镜像构建固定 PyPTO 运行时，加载离线 draft checkpoint，并用同一对卡比较纯 AR、原生 MTP3、固定离线头、全程在线更新和更新后固定头。

## 开始前

- 宿主机有匹配 CANN 9.1.1 的 Ascend 驱动、Docker 和注册的 Ascend Docker Runtime，并有 Bash、Git、curl、Python 3.10+。脚本需要获分配的两张卡。宿主的驱动、Docker 和其他任务由管理员维护。
- 用 `HEAD_PT` 指定离线权重。脚本读取同目录下同名的 `.meta.json`，也支持 checkpoint 中的内嵌元数据，或用 `HEAD_META` 指定单独的文件。元数据包含实际基模 config 与索引 SHA256、训练块宽度、mask token ID 和 GDN 策略。两处都缺失时，向训练方核实后填写 `head-meta.example.json` 模板。
- 默认存储根目录是 `/workspace/models/wangzili`，可用 `STORAGE_ROOT` 覆盖。基模和离线 draft 分别在其下的 `Qwen3.8-27B` 和 `best_tpf_draft`。转换后的 TP2 head、构建输入、数据与 JIT 缓存写入 `orthrus-eval-work`。基模权重约 55.6 GB，完整 draft TP2 两个分片合计约 14 GiB。开启每数据集的更新头导出时再给每份保留约 14 GiB。
- 公司节点需要访问 Quay、GitHub、PyPI、Hugging Face 和数据源，或使用公司允许的镜像。运行时 JIT 依赖所选 PyPTO 提交与 CANN 组合。

## 一键执行

```bash
git clone --single-branch -b feature/qwen38-company-eval \
  https://github.com/wangzili121/online-speculation.git qwen38-eval-code
cd qwen38-eval-code/online-speculation/deploy/company-eval

export NPU_DEVICES=4,5

bash run.sh gsm8k
```

也可单独设置 `MODEL_ROOT`、`HEAD_PT`、`WORK_ROOT` 和 `RUN_DIR`。已有完整基模和运行时镜像时，可以执行 `SKIP_MODEL_DOWNLOAD=1 SKIP_RUNTIME_BUILD=1 bash ./run.sh gsm8k`，复用两者并构建当前评测镜像。每次新实验使用新的 `RUN_DIR`。

`gsm8k` 先拉官方 CANN 9.1.1 的 910B ARM64 开发镜像，固定 digest 见 `runtime.sh`。然后按固定提交下载和构建 PyPTO、Simpler、PTO-ISA，对 PTOAS 0.65 wheel 验 SHA256。构建评测镜像后，下载固定版本基模和 GSM8K，校验并转换离线头，探测两张 NPU，再执行单请求五组对照。输入、生成预算、卡号、TP、同步调度和基模一致，原生 MTP3 使用上游融合 decode。构建日志在 `$WORK_ROOT/runtime-build.log`，参与对照的镜像 ID 与源码版本写进各组结果。

评测脚本通过 HTTPS 下载 GitHub 源码。公开仓库可直接 clone，拉取私有 Qwen fork 时需要有读权限的 GitHub HTTPS 凭据。如果公司机器已安装 GitHub CLI，可以这样配置 Git 认证并验证源码获取。

```bash
gh auth login --hostname github.com --git-protocol https
gh auth setup-git --hostname github.com
bash run.sh sources
```

Serving 从 Qwen fork 的 `a2-orthrus-tp2` 取固定提交 `de3a3358c6781cfeb79b748cfa03cae7188c673c`。在线学习器使用本仓固定提交 `51774d35e4b408c50bc54acaf1bc5b1a9983a3d8`，浅克隆缺该提交时自动拉取。可用 `QWEN_URL`、`LEARNER_URL` 指向 HTTPS 镜像仓。Serving 合入上游 `ed00137` 的 TP2 长上下文 prefill 和 decode 优化。Orthrus 的 verifier 复用原生 decode 的元数据打包和 M16 短块投影，固定 head 专用服务的 draft 归约会跳过填充行，在线学习沿用已验证的归约路径。在线学习器复用单反馈块的梯度缓冲，并在 rank 0 设备上更新对应的 GDN Z 权重分片。PyPTO 工具链与上游的 `pypto.pin` 一致。

### 固定 head 推理对照

`bash run.sh dspark-matrix` 用上游原生 serving `3e5d21c` 跑 AR 和 MTP3，用 `e1a0f70` 跑固定 head 的 Orthrus K8。三组共用 BF16 基模、PyPTO 运行时和同一对 A2 卡。脚本先按 DeepSpec 的官方种子和样本数取题，再从各数据集固定抽最多 128 道，合计 1,006 道候选。超过输入容量的题按编号和长度记录在 `report.json`，同一题单用于三组对照。

三条路径使用同一份 GDN prefill 修复。每个请求的 17–63 token 短块改用逐 token 状态递推，避免 C128 扫描偶发产生 NaN。`report.json` 的 `gdn_prefill_patch` 记录补丁版本。

并发 1、2、4 使用同样的题目和数据集内顺序。每档按该并发度成组发送请求，一组结束后发送下一组。每种方法预热后重放两遍，统一用 greedy、最多 256 输出 token、2048 总上下文，遇 EOS 停止。MTP 每轮最多三个候选，Orthrus 每轮最多七个候选，验证一次最多八行。报告记录实际达到的解码合批大小。

```bash
export NPU_DEVICES=4,5 SKIP_RUNTIME_BUILD=1 SKIP_MODEL_DOWNLOAD=1
bash run.sh dspark-matrix --stream 4 --repeats 1 --max-tokens 32
SKIP_EVAL_BUILD=1 bash run.sh dspark-matrix
```

全量结果在 `RUN_DIR` 下的 `summary.md` 和 `results.csv`，原始报告在 `c1/`、`c2/`、`c4/`。汇总吞吐用所有轮次的实际输出 token 总数除以请求墙钟总时间，并逐轮列出吞吐、接受数、延迟和截断数。MTP3 的目标执行包含融合起草。与对应基线输出分叉的数据集保留原始指标，加速比留空。可执行 `python3 summary_dspark.py "$RUN_DIR" --matrix` 重出汇总。

时间有限时用 `bash run.sh dspark-compact`。它从 DeepSpec 的 GSM8K、HumanEval 和 MT-Bench 各固定抽 64 道题，只跑并发 1 和 2，每档重放两遍。生成设置与上面的固定 head 对照相同。原始报告在 `c1/`、`c2/`，总表在 `RUN_DIR/results.csv` 和 `RUN_DIR/summary.md`。

`bash run.sh dspark-serving` 用同一题单、同一对卡重跑并发 1 和 2，每档一轮。AR 和 MTP3 使用原生 TP2 `3e5d21c`，构建时应用 GDN 短块修复。固定 head Orthrus K8 使用已发布的 `f28b1de`，该版本内置同一短块修复。三组用相同的 1024-token 调度步预算，根据剩余预算切分 prefill，将总上下文设为 4096，保留 1792 输入预算，采用 [DeepSpec 公开评测脚本](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/eval.py) 的 2048 输出上限，遇 EOS 提前结束。所有对照组使用相同 prompt 和停止规则。原生 AR 和 MTP3 开启异步调度，Orthrus 使用当前发布版的同步调度。三组关闭 prefix cache。客户端通过本机 HTTP 收取流式 token，在请求结束时补位。TTFT 和 TPOT 以客户端收到的数据为准。每个数据集独立计时。

```bash
NPU_DEVICES=4,5 SKIP_RUNTIME_BUILD=1 SKIP_MODEL_DOWNLOAD=1 \
  bash run.sh dspark-serving --deepspec-datasets gsm8k
```

上面的命令跑 GSM8K 的固定 64 题子集。加 `--official-limit 0` 使用 DeepSpec 的 500 道 GSM8K 题。省去 `--deepspec-datasets gsm8k` 则同时跑 HumanEval 和 MT-Bench。原生 MTP3 对照使用 greedy，表中注明采样配置和触顶数。临时短测可加 `--official-limit 2 --max-tokens 32`。正式结果在本次 `RUN_DIR` 的 `summary.md` 和 `results.csv`。

`--official-limit 0` 使用官方 3,030 道候选题的完整采样，仍执行相同的上下文预算检查。`--repeats 3` 可重复三轮。`bash run.sh dspark` 可单测一个并发档，默认并发 1、1024 总上下文、192 输出上限和一轮。

`inference` 使用同一对卡和同一请求流比较 AR、原生 MTP3 和固定 head 的 Orthrus。使用与 `dspark` 相同的两份源码。Orthrus 默认 K8、七个候选、greedy，启动时关闭学习器，启用固定 head 专用的起草与验证路径。用 `--concurrency 2` 可另测双请求。

```bash
DATASETS="gsm8k spoc" SKIP_RUNTIME_BUILD=1 SKIP_MODEL_DOWNLOAD=1 \
  bash run.sh inference --context 1024 --stream 128 --holdout 32 --max-tokens 192
```

每个数据集的 `report.json` 都记录代码版本、吞吐、接受数、起草与验证耗时、验证调用数和 greedy 输出一致性。

### K8 双卡对照

`overnight` 只跑 K8，含一个 anchor 和最多七个候选。默认使用 GSM8K，设 `DATASETS="gsm8k spoc"` 可加测 SPoC。单独试更大的块可用 `full --width 16 --candidates 15 --mtp`。

每个数据集按同一种子选取 128 个流请求和 32 个留出请求，单请求、greedy、总上下文 1024、最多输出 192 token。Orthrus 从同一个离线头开始，依次比较固定离线头、全程在线和更新后冻结。在线配置为 last-1、TV、学习率 1e-5、每 32 轮更新、每 4 步发布。

单数据集已有同卡、同配置的 AR 和 MTP3 结果时，可传 `BASELINE_REPORT=/path/to/gsm8k/report.json`，旁边应有原始 `workload.json`。脚本会核对基模、原生 serving 提交、运行包版本、卡号、生成配置和逐请求输入。汇总中的 `baseline_reused` 标明复用项。

已有完整基模和固定运行时镜像时，可从当前目录后台启动。先将卡号换成实际分配的两张卡。若还没有固定运行时镜像，去掉 `SKIP_RUNTIME_BUILD=1`。

```bash
RUN_DIR="/workspace/models/wangzili/orthrus-eval-work/results/gsm8k-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
nohup env RUN_DIR="$RUN_DIR" NPU_DEVICES=4,5 SKIP_RUNTIME_BUILD=1 SKIP_MODEL_DOWNLOAD=1 \
  bash ./run.sh overnight > "$RUN_DIR/overnight.log" 2>&1 < /dev/null &
printf 'PID=%s  Results=%s\n' "$!" "$RUN_DIR"
```

顶层 `results.csv` 在成功后写入，`status.tsv` 记录退出码。汇总和逐组结果在 `k8-c7/` 目录。容器完整日志只写入各数据集的 `run.log`，失败时将末尾片段打印到外层日志。若需要缩短请求流，可以传 `overnight --stream 64 --holdout 16`。每次新对照使用新的 `RUN_DIR`。

已有基模和运行时镜像时，可用 `SKIP_RUNTIME_BUILD=1 SKIP_MODEL_DOWNLOAD=1 bash run.sh overnight-optimized`。这个入口使用独立的 `0ae5958-forward` 评测镜像，先完成 K8 冒烟并核对逐 token 输出、在线发布和每轮验证调用数，通过后用八行 verifier 跑正式 K8 对照。冒烟失败后用原镜像跑同一档。日志分别保存在 `smoke/`、`optimized/` 或 `baseline/`。两种镜像的源码 SHA 与比较口径均写入报告。

普通 `overnight` 仍使用四行目标 verifier。起草宽度大于 4 的配置可能分多次执行目标模型，从 `verify_calls_per_draft_round` 可看出额外调用的频率。

### 单独构建镜像

在 Linux ARM64 上进入 `online-speculation/deploy/company-eval` 目录执行。构建阶段可以在未分配 NPU 时完成。

```bash
docker pull quay.io/ascend/cann@sha256:f77ce64755ff02014513dfacb7a51f9e6b4850400fea097c911b4ed67c96e9cd
bash runtime.sh
bash run.sh build
docker image inspect orthrus-qwen38-company:de3a335-mtp --format '{{.Id}}'
```

`runtime.sh` 下载和编译固定的 PyPTO 工具链，生成 `orthrus-qwen38-runtime:cann911-9875278`。`run.sh build` 在这个镜像上加进 serving、learner 和评测代码。接着用 `bash run.sh model` 下载基模，用 `bash run.sh download` 下载数据。执行 `run.sh prepare` 等价于把这些准备步骤一起跑。

镜像构建默认使用宿主机网络，并将宿主机已导出的代理变量传给构建容器。可以用 `DOCKER_BUILD_NETWORK` 指定构建网络。若基础镜像预设的 PyPI 镜像无法访问，在宿主机确认可用的源后，再通过 `PIP_INDEX_URL` 指定它。默认每次连接等待 30 秒，最多重试两次，可用 `PIP_TIMEOUT` 和 `PIP_RETRIES` 调整。

例如，公司的网络允许访问 PyPI 官方源时，可以执行：

```bash
curl -fsS --connect-timeout 8 --max-time 15 -o /dev/null https://pypi.org/simple/cmake/
PIP_INDEX_URL=https://pypi.org/simple bash ./run.sh gsm8k
```

```bash
# 也可以逐阶段执行
bash run.sh prepare
bash run.sh inspect-head
bash run.sh convert
bash run.sh smoke
bash run.sh full

# 可选子集或采样设置
DATASETS="bird cfbench" bash run.sh full --temperature 1
```

`inspect-head` 会递归列出嵌套张量的路径、shape 和 dtype，并汇总各顶层分组。它只读取结构和元数据，可复用已构建的镜像，无需 NPU 或基模。转换支持包含完整 64 层、未做 TP 切分的 draft state dict，可识别常见的 `draft_state_dict` 和 `state_dict` 包装及明确标注的 draft 参数名。用 `weights_only=True` 读取，逐张量检查 shape、dtype 和有限值，再按 Qwen TP 规则切成两个分片。未知 key 布局、缺层、LoRA 或优化器才有的 checkpoint 需要训练方导出标准 state dict。已有原生 TP2 `manifest.json` 目录可直接设 `HEAD_ROOT`。

Goal Plus 的 `goal-plus-orthrus-draft-deployment-v1` 交付格式也可以直接转换。将同一 step 的全部 rank 文件放在一个目录，并把 `HEAD_PT` 指向该目录。转换会核对所有 rank 和训练基模哈希，在 CPU 上把分开的 Q 和 gate 按 head 交错打包，再按张量布局重分成 TP2。该格式自带训练元数据，训练源匹配时即可使用。可先用单个 rank 运行 `inspect-head`，查看 `checkpoint_info.base_weights_match_pinned_bf16`。

基模下载期间可以先运行 `HEAD_PT=/path/to/rank-directory bash ./run.sh check-head`。这个命令复用已有镜像，在 CPU 上检查 rank、step、训练基模哈希、张量名称、形状和 dtype。正式转换还会校验实际下载的基模，检查张量的有限值和跨 rank 的重复参数。

基模的 18 个权重分片默认从官方 ModelScope 仓并行下载，默认 4 路，可通过 `MODEL_DOWNLOAD_WORKERS` 调整。每 15 秒报告已写入大小与完成文件数。每个完成的分片按固定 Hugging Face 版本的 SHA256 校验，已完成分片会复用，未完成分片会续传。配置、分词器等小文件仍从固定的 Hugging Face 版本下载。需要由 Hugging Face 下载全部权重时，设置 `MODEL_SOURCE=huggingface`。切换下载源前先停止原下载，并保持相同的 `MODEL_ROOT`。

```bash
bash ./run.sh model
```

基模需保留 `.cache/huggingface/download/config.json.metadata`，供模型代码验证 HF revision。公开数据保留固定版本及哈希。


### 单请求 K32 对照

`bash run.sh dspark-k32` 在同一对 NPU 上对比原生 AR、MTP3 和固定 head 的 Orthrus K32。默认用 GSM8K、HumanEval 和 MT-Bench 各 64 题，greedy，单请求一轮。上下文 2048，输入上限 1792，输出上限 256，遇 EOS 停止。客户端按 `dspark-serving` 的流式方式计时，调度步预算为 1024。

固定 head 的评测镜像只加入两个锁定版本的 Qwen serving 源码和评测脚本。宿主机用 GitHub HTTPS 拉取缺失的版本，将源码直接写入 Docker 构建目录。四份 Goal Plus 训练分片由镜像内的转换脚本合成 TP2。运行时镜像与基模齐备时，设置 `SKIP_RUNTIME_BUILD=1 SKIP_MODEL_DOWNLOAD=1` 即可复用。短测通过后加 `SKIP_EVAL_BUILD=1` 复用同一评测镜像。

Orthrus 使用 `45c05b4`，融合单请求 K32 起草的卷积和归并后的归一化，并融合八行验证的 FFN 尾部归一化和 GDN 门控。原生 AR、MTP3 使用 `3e5d21c`，两份源码使用同一 PyPTO 版本。

默认每个 K32 块最多提出 31 个候选。若需要测候选上限，可设 `K32_CANDIDATES=7` 或 `15`。验证每次最多处理八行，越过前一个验证块后才会提交下一次验证。`results.csv` 记录平均接受数、起草和验证耗时，以及每个起草轮次的验证调用数。

### 单请求块宽对照

`bash run.sh dspark-widths --widths 8,16` 使用同一份 head 和同一批题，对比 K8/7 与 K16/15。省略 `--widths` 时也会测 K32/31。每个数据集取 64 题，各组只跑一轮。AR 和 MTP3 先在 K8 阶段测一次，后续各档校验配置与逐题输入后复用同一基线。K16 使用可切换为 16 行的验证路径，K8 和 K32 使用八行验证。汇总写入运行目录的 `summary.md` 和 `results.csv`。

已有同镜像的完整 K8 结果时，可设置 `RESUME_K8_FROM=/path/to/previous-run/k8`，并使用新的 `RUN_DIR` 跳过 K8。保留原来的题集、生成配置和物理卡，后续档直接复用旧报告的 AR 和 MTP3 数据。

`bash run.sh dspark-4k` 使用 4K 优化提交，在单请求下对比 greedy AR、MTP3、K8/7 和 K16/15。九个 DeepSpec 题集各取至多 64 条，每组一轮。输入和新生成 token 上限均为 2048，遇到 EOS 提前结束。汇总表记录 draft 接受数，`results.csv` 同时记录包含主模型补发 token 的每轮产出。原生 MTP3 的 TP2 路径使用 greedy。

`bash run.sh k16-one-pass /path/to/4k-run/k16` 用原报告对应的镜像、TP2 head 和题目重测线性 K16。每个起草轮次从第一段使用 16 行 verifier。校验基线设置和逐题输入后复用已有 AR、MTP3 数据。新运行目录生成 `summary.md`、`results.csv` 和完整的 `report.json`。

`bash run.sh deepspec-online /path/to/4k-run/k16` 用同一初始 TP2 head 分别测 MT-Bench、Alpaca 和 Arena-Hard-v2。每组用原评测口径从公开样本取至多 64 条，按 2048 输入 token 上限筛选、去重，并保留最后 16 条作留出。所有组用 4096 上下文、最多 2048 新 token、K8、greedy 和同两张卡。在线组用 last-1、TV、学习率 `1e-5`，每 16 个验证轮次更新一次，每 4 步发布一次。各 rank 在卡内采集历史 KV，再经主机汇总给学习器。冻结组在独立的固定 head worker 上加载最后发布的权重。已有九数据集评测镜像时可直接复用，学习器源码来自当前分支。稀疏检出时用 `git sparse-checkout add online-speculation/src` 同步学习器源码。`summary.md` 同时给出端到端在线吞吐、扣除同步学习器回调时间的折算吞吐以及留出题的真实冻结吞吐。`report.json` 保留反馈、训练和发布计数。

用 `ONLINE_DATASETS=gsm8k bash run.sh deepspec-online /path/to/4k-run/k16 --replay-seen` 测数学应用题。该入口沿用同一套配置，额外用最终冻结的 head 回放在线请求流。留出题表中列出初始 head 和更新后 head 的每轮接受数，独立于同题回放结果。

`bash run.sh arena-writing-data` 下载并校验带官方类别和语种标签的 Arena-Hard-v2 题单。`bash run.sh arena-writing /path/to/4k-run/k16 --replay-seen` 用同一份 head 跑两个英语请求流：48 条创意写作，以及交替排列的 24 条相同写作题和 24 条输入长度相近的综合难题。两组各最多更新 128 步，舍弃原 4K 报告已经测过的 Arena 题，并用同一批独立的 16 条写作题比较更新前后的冻结 head。根目录的 `summary.md` 记录实际更新、发布和监督位置数。`writing/` 与 `mixed/` 分别保存端到端在线吞吐及同题回放。

已有同一轮的完整 K8 和 K16 报告时，可设置 `RESUME_K8_FROM`、`RESUME_K16_FROM` 指向两个结果子目录，在新的 `RUN_DIR` 执行 `bash run.sh dspark-4k --widths 8,16,32`。脚本复用原评测镜像和基线，只测 K32/31，再生成三档汇总。若先前覆盖了非默认参数，补测时应传入相同的参数。

`bash run.sh ubtree-probe /path/to/4k-run/k16` 复用原镜像、同一份 head 和已保存的 AR 输出，只请求 K16。默认在 MBPP、HumanEval、LiveCodeBench、MT-Bench 各抽 12 条，可用 `--ubtree-probe-count` 调整。它读取已有 draft logits 来核对首次拒绝的排名，并统计前两位次选可能补回的 token 上限。只需回传 `ubtree_summary.json`。该文件只包含聚合数据和版本信息。探针仍执行单链验证，读回 logits 的额外开销不参与吞吐比较。

`bash run.sh ubtree-replay /path/to/4k-run/k16` 比较 K16 单链、在第 1–2 位分叉、在第 3–6 位分叉三种策略。MBPP 和 HumanEval 各取和排名探针相同的 12 条。每棵树保持原候选预算，默认最多 15 个候选加 anchor，从主链尾部给唯一的三节点分支腾位置。分叉点选候选分差最小的位置，分差超过 0.5 时走单链。保存的 AR 输出仅在建树后选择路径，PyPTO 仍验证该路径并更新状态。`ubtree_replay.json` 记录生成整条请求的真实起草轮数和逐 token 一致性。这是选路上限实验，验证树的端到端耗时需要在并行树 verifier 上实测。

`bash run.sh ubtree-live /path/to/4k-run/k16` 比较 K16 单链和两种延后验证的分支复用策略，默认在 MBPP 和 HumanEval 各抽 24 条。主模型实际拒绝第 1–2 位或第 1–6 位时，如果纠正 token 正好是 draft 次选且 logit 差不超过 0.5，则将旧候选尾部最多 7 个 token 交给下一轮原有 verifier，跳过该轮 draft forward。复用限同一请求、确切位置与 anchor，每个候选块至多复用一次。保存的 AR 输出用于核对最终序列。三种策略按请求轮换顺序，热身不计时，`ubtree_live.json` 记录端到端吞吐、完整起草次数、复用接受数和校验开销。

UBTree 评测命令默认按保存报告中的 manifest 和两个 TP 分片的 SHA-256 查找已转换的 head，并优先使用报告中的本地镜像。权重放在其他目录时，可以用 `HEAD_ROOT` 指向当时使用的 TP2 目录。

`bash run.sh ubtree-parallel /path/to/4k-run/k16` 用相同的 16 行验证预算测试同轮分叉。每个 draft 位置保留 Top‑8，按累计候选概率和预计能多接受的 token 数选两条续写。两条续写在同一次主模型调用中验证，共用已提交的历史 KV。尾页写时复制，各分支独立推进卷积和 GDN，最后只提交胜出的分支。预算包含两条续写中重复计算的前缀行。脚本在 MBPP 和 HumanEval 上和普通 K16 交替测速并核对 AR 逐 token 输出，结果写入 `ubtree_parallel.json`。

加 `--ubtree-linear-sweep` 会在同一批题上比较普通 K16、每轮最多送入 4、6、8 行的线性验证及一次调用验证整个 K16 块。各组都执行相同的 K16 起草，结果同时按实际输入行数统计验证调用和墙钟耗时。

`bash run.sh ubtree-suite /path/to/4k-run/k16` 在一次模型加载中运行上述线性对照和同轮双分支。每个数据集默认取 12 条，沿用已保存的 AR 输出和相同的 K16 head。另沿普通 K16 的前缀，用全词表归一化的 draft 分数做 DDTree 最优优先搜索，比较 8、16、32 个节点（含 anchor）的覆盖长度。这部分独立回放，无需编译共享前缀的树形 verifier，计时仅用于独立的实机组。完整输出为 `ubtree_parallel.json` 和 `ubtree_summary.md`。

可以在冻结 Orthrus 的前提下额外训练相邻候选打分器。先用独立训练集准备每行包含 `tokens` 的 JSONL，传入 `UBTREE_TRAINING_PROMPTS` 运行 `ubtree-parallel`，采集 temperature 1 的目标 logits 和 draft 特征。再用 `bash run.sh ubtree-train /path/to/ubtree_teacher.pt /path/to/selector.pt` 训练。评测时用 `UBTREE_SELECTOR=/path/to/selector.pt` 加入有打分器的对照组。训练在每行的候选上重归一化教师概率，权重绑定到采集用的 Orthrus head。

## 数据和对照组

| 数据 | 请求流 | 独立留出 |
| --- | --- | --- |
| BIRD SQLite Mini-Dev | 官方题面与 evidence，加同一份紧凑数据库 DDL，按数据库分段 | 不同题目，同类数据库可以重复 |
| CFBench | 中文约束遵循，取 ToB 来源，按领域分段 | 另一批问题 |
| GSM8K | 官方 train | 官方 test |
| SPoC | 官方 train，伪代码转 C++ | 官方 problem-disjoint test |

默认每个数据集 128 个流请求、32 个留出请求，输入加输出上限 1024 token，最多生成 192 token。BIRD 使用公开的 2026 Mini-Dev SQLite 题和官方输入中的完整 DDL，移除字段注释和样例值以适配上下文。只把题面、schema 和 evidence 交给模型。CFBench 不把评判细则或参考答案交给模型。在生成预算内筛题，原始 ID 和实际 token 写进 `workload.json`。这里的结果是推理性能，greedy 逐 token 核对主模型输出，不计算各基准的官方任务分。

每个数据集从同一份离线权重和新 Adam 状态开始。各组的请求顺序、卡号、TP 和公共模型配置相同。

1. 纯 AR，关闭投机和学习。
2. 原生 MTP3，使用基模自带的头，每轮最多三个候选。通过 `gsm8k` 或 `full --mtp` 启用，固定 greedy。
3. 加载离线 Orthrus 头，起草并验证，关闭学习。
4. 从相同离线头开始持续更新到请求流结束，计入反馈、训练和发布。
5. 使用最后实际发布的 Orthrus 头，关闭学习并回放同一批请求。在独立留出请求上补跑 AR、MTP3、离线头和更新后头。

纯 AR 和 MTP3 分别用各自的原生 runner，Orthrus 三组共用一个 runner。镜像构建、模型加载、编译和预热排除在计时之外。汇总表列出三种 Orthrus 相对 AR 和 MTP3 的吞吐差异，以及 MTP3 的 greedy 分叉情况。

首轮默认 greedy，K8、最多 7 个候选，TV 蒸馏、last-1、学习率 `1e-5`、每 32 个起草轮更新、每 4 步发布。若 head 平均接受 4–5 个 token，从 K8、7 候选开始。用 `--width 8 --candidates 5` 在同题上复测可单独评估候选上限。当前 verifier 每次最多验证 4 行。单请求一轮接受 5 个候选并在第 6 个位置输出校正 token 时，会跑两次目标模型验证。`--width 32` 可测完整物理块，也可用 `--stride 16` 或 `--stride 64` 做开发流对照。设置这些参数时，所有组继续共享同一请求与模型配置。

输出目录可设 `RUN_DIR`。每套数据的 `report.json` 保存逐组吞吐、接受率、TTFT、TPOT、已发布版本和更新计时。Orthrus 还记录每起草轮的目标模型调用次数和同步验证耗时。单请求、最多 7 个候选时，验证调用次数除以起草轮数再减 1，即为需要第二次验证的轮次比例。最后自动生成 `summary.md` 与 `results.csv`。将 `SAVE_UPDATED_HEADS=1` 加到 `full` 可把每套数据实际用于冻结组的 TP2 头另存下来。

## 验证范围

- `c619e3d` 评测镜像用固定 CANN 9.1.1 和 PyPTO 工具链构建，已在官方基模和已有完整 head 上通过 GSM8K K8 七候选预检。预检选出了 128 条流请求和 32 条留出。
- 用已有完整 64 层头还原为 `.pt` 再走容器转换，TP2 两份分片逐张量核对通过。
- `c619e3d` 的起草归约和 verifier 元数据两项优化分别通过了真实 TP2 同请求对照。使用 Goal Plus 交付 head 的完整五组结果以本节点实测为准。
- 前一版 serving 使用已有四层头完成 GSM8K 短测及留出，实际更新并发布 22 次。镜像与源码版本随报告记录。
- GSM8K 五组流程已通过评测镜像预检、模拟请求和汇总检查。交付的离线头由脚本在正式计时前校验并转换。
- 在线学习器 `51774d3` 在真实 TP2 上完成了 20 次连续 last-4 更新与发布，新旧路径的 token、接受和拒绝计数、抽查权重均一致。
- 短块 verifier 的 M16 投影在真实 TP2 下通过了 33 行全词表 logits 和 9 组提交或回滚状态的逐位对照。

`bash run.sh ddtree32 /path/to/4k-run/k16` 测单次验证的线性 K16 和共享前缀的 DDTree32，默认使用原报告中 MBPP 和 HumanEval 各 12 条请求。两组用同一个 K16 draft 和同一份离线 head。DDTree 每轮从全词表归一化后的分数构建至多 32 个节点的树，预算含 anchor。词表分段统计和候选筛选通过一次 PyPTO 调用完成，CPU 合并候选后用两路堆扩展建树。主模型一次计算整棵树，每个节点只读自己的祖先，卷积和 GDN 继承父节点状态。在所有分支都停留在同一个未填满的 KV 页时，直接组装原生 Attention 的尾段输入，在一页暂存各节点的 KV。分支填满或跨过页边界时，路径上的节点共享可见范围相容的 KV 尾页。验证完成后，接受路径的 KV 长度和递推状态进入下一轮。

加上 `--ddtree-compare-16` 可同时测 16 节点树。两档沿用同一个 K16 draft。16 节点档使用物理 16 行的验证前向，32 节点档使用 32 行。树验证直接输出 greedy 决策。连续的父子节点可在 GDN 递推中复用片上的 FP32 状态。

树的两路堆扩展遵循 DDTree 的最优优先搜索。候选使用跨 TP 分片的全词表归一化分数，并沿用 greedy 的同分 token ID 顺序。[DDTree 作者实现](https://github.com/liranringel/ddtree/blob/master/ddtree.py)

`ddtree32.md` 汇总吞吐、验证次数和 AR 分叉。`ddtree32.json` 同时记录起草、全词表归一化、候选读回与建树、树输入准备、decode 阶段验证前向和状态提交的墙钟耗时。两组逐请求轮换顺序，性能比较使用两组都与保存的 AR 序列一致的请求，分叉数随报告保留。

`bash run.sh ddtree32 /path/to/4k-run/k16 --ddtree-adaptive` 对比单次验证的线性 K16 和按需分叉的 16 节点树。每轮复用 K16 起草已经输出的两个 TP rank 的局部胜出 token 和分数。有一个早期位置的分差小于等于阈值时，从另一 rank 的候选接一条三节点备选，保留主链的前 12 个候选。同一 KV 页内才开树，其他轮次复用原草稿走线性验证。此策略省去了额外的词表筛选设备调用和词表归一化。对照默认在 MBPP、HumanEval、LiveCodeBench 和 MT-Bench 各抽 12 题，使用原 4K 题单、head 和 AR 输出。`--ddtree-max-gap` 可调分差，默认 0.5。`ddtree-adaptive.md` 汇总实测吞吐、开树轮数和逐 token 校验，另在普通 K16 的前缀上回放五档阈值，记录覆盖差异。

加 `--ddtree-exact` 同时测精确次选。它只筛前四个候选位置，使用 PyPTO 分段筛选后合并全词表 Top‑2，基于同一位置的 logit 差开树。这样也能选中两个最高分都在同一 TP rank 的备选。两种次选策略共用同一份 16 行 verifier，并在计时前预热树路径。
