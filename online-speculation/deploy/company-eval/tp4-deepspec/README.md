# Qwen3.8-27B TP4 性能对照

在同四张 Ascend A2 上先后运行 vLLM-Ascend 原生 MTP3 和 PyPTO Orthrus K16。两边使用同一份 BF16 基模、相同的输入 token ID、greedy、EOS、流式 SSE、连续补位和 2048-token 调度步预算。关闭前缀缓存。默认并发 1、2、4、8，各一轮。Orthrus 加载离线 head 后冻结，使用已发布的双行组、四请求和八请求路径。vLLM 使用 FULL_DECODE_ONLY 和内置三候选 MTP。

| 题集 | 正式请求数 | 已核对的输入长度 |
| --- | ---: | ---: |
| GSM8K | 500 | 52–216 token |
| LiveCodeBench | 500 | 232–1853 token |
| MT-Bench | 80 | 24–371 token |

题源、抽样顺序、首轮对话、non-thinking 模板、EOS 和 2048 新 token 上限来自 DSpark 公开评测。脚本锁定 seed 980406 和 JSONL 哈希。4096 是本次共用服务窗口，1080 条请求都能保留完整的 2048 输出预算。DSpark 论文用 temperature=1，当前 TP4 Orthrus HTTP 服务只支持 greedy，所以两端都设为 temperature=0。并发档和墙钟吞吐用于本次 serving 对照。 [DSpark 论文](https://arxiv.org/html/2607.05147v1#S4.SS1) · [DeepSpec 评测代码](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/eval.py) · [抽样与模板](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/deepspec/eval/base_evaluator.py#L514-L542)

## 黄区准备

进入个人仓的评测目录。私有 GitHub 仓使用宿主机现有的 HTTPS PAT 凭证。

```bash
export REPO=/home/wangzili/qwen38-orthrus-after-training/online-speculation-tp4-bench
export BENCH_BRANCH=codex/qwen38-tp4-deepspec-bench
if [ ! -d "$REPO/.git" ]; then
  git -c http.version=HTTP/1.1 clone --depth 1 --single-branch --sparse \
    -b "$BENCH_BRANCH" https://github.com/wangzili121/online-speculation.git "$REPO"
else
  git -C "$REPO" -c http.version=HTTP/1.1 pull --ff-only
fi
git -C "$REPO" sparse-checkout set online-speculation/deploy/company-eval
cd "$REPO/online-speculation/deploy/company-eval/tp4-deepspec"

export WORK=/workspace/models/wangzili/orthrus-eval-work
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export ORTHRUS_HEAD="$WORK/heads/9019387c05413a69a5faad881726d922c921a783c2577b277524d5ec87922fef/embedded"
export DATA_DIR="$WORK/data"
export NPU_DEVICES=4,5,6,7
npu-smi info

PIP_INDEX_URL=https://pypi.org/simple bash setup.sh
```

将 `NPU_DEVICES` 改成同组的四张空闲卡。`ORTHRUS_HEAD` 指已转换的梁博全层权重目录，里面有 `manifest.json` 和 `rank*.safetensors`。上面的路径取自此前黄区报告，同一个 full head 的 TP2 或 TP4 导出均可供 TP4 服务加载。若换过权重，填最新导出目录。原始 `best_tpf_draft` 如需转换，在之前的 company-eval 目录运行 `HEAD_PT=/workspace/models/wangzili/best_tpf_draft bash run.sh convert`。

`setup.sh` 通过 HTTPS 将 PyPTO serving 的 `66f4f26` 拉到 `$WORK/tp4-deepspec/serving`。它依次检查本地 runtime 镜像和既有的 HW 环境评测镜像，核对 PyPTO `9875278`、Simpler `c1f89ea`、PTOAS `0.65` 和已安装的 runtime 扩展。找到兼容镜像就复用。缺少兼容镜像时调用同仓的 `runtime.sh`，从公网拉取 CANN 基础镜像并用 host 网络构建。评测启动时只读挂载新 serving 源码，运行时准备 K16 图。

vLLM 默认使用官方 A2 Ubuntu 发布镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1`。`setup.sh` 拉取 ARM64 版本并核对镜像 ID，运行时用同一个 ID 启动。2026-12-11 确认此前的 nightly 摘要已无法从 Quay 拉取。若 Quay 下载慢，可以把 `VLLM_IMAGE` 改为官方文档列出的 `quay.nju.edu.cn/ascend/vllm-ascend:v0.32.0rc1`，脚本会校验相同的 ARM64 镜像 ID。 [官方 A2 镜像及镜像站](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/getting_started/installation.html#pull-the-image)

已有 PyPTO 宿主环境可以通过 `PYPTO_ENV` 激活，同时用 `BENCH_PYTHON` 指向安装了 `transformers` 和 `httpx` 的 Python 3.10+。走宿主环境时清除 `PYPTO_IMAGE` 和 `BENCH_IMAGE` 的自定义值。 [TP4 runtime 要求](https://github.com/wangzili121/Qwen3.8-27B/tree/66f4f26a513da55d0f72be1b21b12df36a0ec47a/pypto-serving-qwen3.8-27B-tp4#run)

## 短测与正式运行

短测每个数据集取前 8 道、最多生成 64 token，先验最小和最大并发。首次启动仍要加载模型和准备设备图。

```bash
RUN_DIR="$WORK/results/tp4-deepspec-smoke-$(date +%Y%m%d-%H%M%S)" \
  CONCURRENCY=1,8 bash run.sh smoke
```

短测成功后正式运行。

```bash
export RUN_DIR="$WORK/results/tp4-deepspec-full-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
nohup bash run.sh full >"$RUN_DIR/driver.log" 2>&1 </dev/null &
printf 'PID %s\n结果目录 %s\n' "$!" "$RUN_DIR"
```

脚本自动从 DeepSpec 公网快照获取三个 JSONL，也接受 `DATA_DIR` 中哈希一致的已有文件。同一个结果目录用相同参数重跑可以跳过已经完成的评测单元。可用 `ARM=mtp3` 或 `ARM=orthrus` 单独跑一边。两边的报告齐全时合并成 `summary.md` 和 `summary.csv`。用 `CONCURRENCY=1,2,3,4,5,6,7,8` 可覆盖所有并发值。

`NPU_DEVICES` 始终填写宿主机物理卡号。PyPTO 容器将所选四张卡映射到内部的 0、1、2、3，加载模型前对四张卡各运行一次 AICore 探针。结果仍记录实际使用的物理卡。

## 结果

- `summary.md` 记录双方端到端吞吐、相对增益和平均接受数。
- `summary.csv` 还记录实际输出 token 数、触顶率计数、TTFT／TPOT 均值和分位数、输出差异、原始接受与提议计数，以及 PyPTO 路径的调用次数和计时。
- 每个数据集和并发的 JSON 有逐请求结果、输出哈希、版本和模型标识。吞吐按实际生成 token 除以完整请求流墙钟，含 prefill，预热单独计时。TTFT 取首个输出事件，TPOT 取首末输出事件间隔除以其余输出 token 数。
- `draft_accepted_per_round` 只统计接受的草稿 token，`acceptance_length` 采用含一枚主模型 token 的口径。跨后端记录生成差异和实际输出长度，LiveCodeBench 只用于 serving 负载。
