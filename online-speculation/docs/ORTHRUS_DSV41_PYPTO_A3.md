# Orthrus-DSV4.1 单机 16 卡验证

本分支的验证入口使用一台主机上的 16 张 Ascend A3 卡，拓扑为 DP4、TP4、EP16。Serving 基于 [A3 Serving PR #1](https://github.com/co-agent-serving/DeepSeek-V4.1-Flash-A3/pull/1) 的 `085fde1`。

## 代码版本

| 仓库 | 分支 | 配套提交 |
| --- | --- | --- |
| [pypto-lib](https://github.com/wangzili121/pypto-lib) | `feature/orthrus-dsv41-a3` | `a784750539788d42c53e46e1997107f8a894d2d2` |
| [DeepSeek-V4.1-Flash-A3](https://github.com/wangzili121/DeepSeek-V4.1-Flash-A3) | `feature/orthrus-dsv41-a3` | `5a3170392b5e635fb33abdb47346c00cd0b0b807` |
| [online-speculation](https://github.com/wangzili121/online-speculation) | `orthrus-dsv41-pypto-a3` | 本文所在提交 |

Lib 提供模型、起草、验证和在线更新。Serving 通过 `PYPTO_LIB_ROOT` 加载对应模型包，并处理请求和流式输出。本仓维护效果实验、数据集和报告。更新 Lib 或 Serving 时，在这里更新配套提交和受影响的验证命令。

每轮算子和 Serving 的形状、历史长度、时间及精度见 [优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md)。

## 公司机单仓构建

从实验仓根目录运行 `bash online-speculation/runtime/pypto_dsv41_a3/company/build.sh`。Lib 和 Serving 的运行源码随实验仓交付，构建时读取仓内快照。云道镜像从同目录的 `toolchain.env` 读取通过在线整图预检的 PyPTO、Simpler 和 PTOAS 版本。部署使用镜像内的 `/opt/orthrus/run-cloud.sh`。更新 Lib 或 Serving 后运行同目录的 `sync-sources.sh` 并提交快照和来源提交。参见 [单仓构建与同步](../runtime/pypto_dsv41_a3/company/README.md)。

## 云道 0.0.2 的 FFN 输入回归

K16 last-1 在线短测的第 39 层反向缓存中，FFN 输入第 2、4、5 行出现非有限值。同轮保存的 FP32 残差和 mHC 混合系数可重算出有限结果。修订让选中的 DP 组在训练后缀用现有 `hc_head` 直接写入持久 BF16 槽位。MoE 从该槽位读取，反向复用同一地址。其他路由、归一化、反向及 Adam 的输入布局保持兼容。

| 环境 | K / 范围 | 配置与结果 |
| --- | --- | --- |
| 910B3 单卡，0.0.2 镜像 | K16 last-1 | 真实第 39 层 mHC/RMSNorm 权重，40 个层级作用域，lane 2 执行 32 轮。槽位内的 FFN 输入和 FP32 参考转 BF16 逐位一致，归一化通过参考检查。 |
| Simpler CPU 模拟，0.0.2 工具链 | K16 last-1 / last-2 | TP4；原生 Attention 输出归并、mHC、MoE owner 取行、保存写入。每 rank 分别检查 16/4 轮，BF16 槽位逐位一致。 |
| Simpler CPU 模拟，0.0.2 工具链 | K16 第 39 层 | DP4/TP4/EP16；运行原生 MoE 路由、专家计算、回传。fixture 每个 rank 的专家槽使用该 rank 的同一组真实 W8A8 参数。对同一输入，前后两版的缓存、mHC 后处理、路由 ID 和路由权重逐位一致。缓存复用连续 4 轮依次覆盖 DP2、DP0、DP3、DP2。 |
| Simpler CPU 模拟，0.0.2 工具链 | K16，第 39 层反向，7 个教师位置 | 使用上一条前向保存的槽位和路由，运行原生 EP16 专家反向回传，38 个路由专家 ID，FP32 FFN 输入梯度相对 L2 为 0.224%。给定专家输入梯度的单独对照为 0.222%。CPU 模拟使用 180 秒调度等待，生产超时保持原值。 |
| 0.0.2 编译器和运行时 | K16 last-1 / last-2、K8 冻结 | 当前 Lib 的 EP16 整图编译与 Draft manifest 校验均通过。云道原版 Lib 的最小修订通过 Serving `--prepare-only`，按 DP4/TP4/EP16 注册 Prefill、Decode、Draft 及在线更新共 33 张图、56 个 callable。 |

`validate_dsv41_a3_ffn_boundary.py` 可用 `--last-layers 1/2` 复查 TP4 固定槽位。测试替换 Attention 投影和 MoE 输出，保留相关调度和写入路径。云道实测见下方的 16 卡短测记录。

### 0.0.2 在线短测补丁

0.0.2 用的新版 TV 与首步零梯度保护已通过同镜像的 33 张图、56 个 callable 编译和宿主注册。111 真卡通过 Adam 可恢复序列，三张通信测试图和全词表 TV 交错执行 32 次并正常回收。EP16 CPU 重放通过真实第 39 层专家反向。云道短测脚本单次进程内做 AR、固定 Draft、三次在线更新及更新后留出请求，终端按 30 秒报告阶段。若清理失败，终端保留 Draft 或 Verify 的首错；若 loss 梯度全为零，则打印 FP64 参考在 BF16 上仍有多少非零元素。较早的 p2:comm_d0 短测只留下窗口回收错误。[脚本和单层证据](validation/dsv41/pypto-a3-online-layer-replay-20261203.json)

### 云道整图零梯度定位

K16 last-1 的云道短测捕获 3 次，每次 7 个教师位置。FFN 原始输入与归一化缓存全部为零。TV、LM Head、FFN 和 FFN mHC 的已检查梯度有限且非零，Attention Post 输出开始全零，Adam 跳过三次更新。权重切片诊断原先把内部地址传给了设备回读。用分配基址和切片字节偏移的修正通过 910B3 实卡验证。

同环境在 111 上以真实第 39 层 W8A8 权重做 EP16 CPU 单层重放。交替运行普通 Draft 和捕获，DP0 与 DP2 的 Attention 后混合系数、FFN 输入、归一化缓存均非零。原生 Attention Post VJP 对照 FP64 的最大相对 L2 为 1.12e-7，TP4 广播逐位一致。主动将保存的 Attention post-mix 清零，可复现输入梯度非零而输出投影梯度全零。还原系数后梯度逐位恢复。验证脚本可用 `--a3 --simulator --block 16 --last-layers 1 --fixture-tp 4` 复跑该对照。[本轮证据](validation/dsv41/pypto-a3-cloud-gradient-boundary-20261203.json)

一次定位短测在 K16 last-1 的首个训练请求执行前为活跃捕获槽位打标记。终端的 FFN_TAPE 显示未写和已写为零的行数。FFN_ATTN_GRAD 对照捕获后与 VJP 入口的系数，并使用相同梯度输入在 CPU 上计算 Wo 梯度参考。标记的保留与覆盖在 910B3 上验证通过。0.0.2 镜像中的启动脚本也通过五种注入状态的终端输出验收。此短测用于确定修复位置。

### Draft 计数缓冲的继承修复

Draft 原来在子进程启动后才分配共享的 `moe_num_tokens` 张量。旧版 0.0.2 工具链在 SIM 中从子进程复制该地址时段错误，随后只在退出处报告通信窗口回收异常。独立测试确认故障地址等于父进程新分配的计数地址。Serving 在启动 worker 前分配并登记这段共享内存，将原张量传给 Draft。0.0.2 既有 Prefill 和 Decode 产物的校验通过。

111 用真实第 39 层 W8A8 权重按 EP16 回放原生 Draft 结尾，保留原生参数形状。修复前在冻结 Draft 复制输入时失败。修复后冻结与捕获的 7 个候选 token 相同，Attention 系数、FFN 输入及归一化缓存的 7 行全部写入且有限。随后执行一次普通 Draft，待反向的 79 个张量逐位一致。控制张量前置分配也在 910B3 上验证。用原生第 39 层捕获与 7 行构造教师反馈跑完整 reverse、Adam 和发布，梯度范数 74.0464，版本升到 1，实际执行的 FP32 sink 分片 16 个元素全部改变。[原始边界与证据](validation/dsv41/pypto-a3-draft-host-count-fix-20261203.json)

### 2026-12-04 云道 16 卡短测

0.0.2 镜像使用真实 W8A8 权重，K16 last-1，Verify 宽度 8。原失败用例的整模短测 `grad-smoke.2Vw6bU` 通过，三次更新均生效，版本依次升至 1、2、3。固定、在线和更新后冻结起草均通过同组 AR 的 greedy token 对照。

| 更新版本 | 教师位置 | TV loss | 梯度范数 | Wo 梯度最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 7 | 0.879939 | 34.213677 | 0 |
| 2 | 7 | 0.855907 | 31.561707 | 0 |
| 3 | 7 | 0.773681 | 39.123139 | 0 |

三次更新均无异常梯度分片。每次捕获的 Attention 后混合系数、FFN 输入和归一化缓存都通过写入检查，未写、全零和非有限行计数均为 0。GSM8K 接受率和端到端吞吐待独立测量。[终端证据](validation/dsv41/pypto-a3-draft-host-count-fix-20261203.json)

## 准备

从本仓根目录执行。将 `LIB_ROOT` 和 `SERVING_ROOT` 指向上表的 checkout，`DEVICES` 填分配到的 16 张可见卡，按 rank 顺序排列。Python 环境使用 Serving 的 `pypto.pin` 对应的 PyPTO、Simpler、PTOAS 及 A3 CANN。

```bash
export LIB_ROOT=/path/to/pypto-lib
export SERVING_ROOT=/path/to/DeepSeek-V4.1-Flash-A3
export CHECKPOINT=/workspace/models/Eco-Tech/DeepSeek-V4.1-Flash-w8a8
export HEAD_DIR=/workspace/orthrus-dsv41-a3/head-k16
export RESULTS=/workspace/orthrus-dsv41-a3/results
export DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

python -m pip install -r "$SERVING_ROOT/pypto-serving-deepseek-v4.1-flash-a3/requirements.txt"

# 已有与该 checkpoint 和 K16 匹配的 BF16 head 时，直接设置 HEAD_DIR。
PYTHONPATH="$LIB_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  python -m models.deepseek_v4_1_flash_a3.orthrus_draft.initialize \
    --checkpoint "$CHECKPOINT" --output "$HEAD_DIR" --mask-token-id 128803 --block 16
```

## 先跑 smoke

```bash
STUDY=online-speculation/scripts/run_dsv41_pypto_a3_study.py
python "$STUDY" --serving-root "$SERVING_ROOT" --lib-root "$LIB_ROOT" \
  --smoke --output "$RESULTS/smoke.json" \
  --model-root "$CHECKPOINT" --devices "$DEVICES" \
  --max-model-len 512 --chunk-size 128 --prefill-moe-slab-rows 64 \
  --orthrus-head "$HEAD_DIR" --online-last-layers 1 --update-every 1
```

通过条件是 greedy 输出与 AR 逐 token 一致，且完成至少一次在线更新。复用图时，取终端 `A3_SERVING_GRAPH_DIR` 后的可写目录。从旧版升级时使用新目录，重新编译匹配的 Draft 和在线后缀图。

在同一个 smoke 进程加 `--verify-gate` 可复用已加载权重，遍历当前 Verify 宽度的全部接受长度，并检查连续拒绝、跨页续算和教师行对齐。加 `--verify-width 16` 可用宽度 16 执行相同门槛。新版本的图清单会显示 `v41-a3-u8-paged128-prefix-commit-v2`。

## GSM8K 对照

云道 0.0.2 镜像使用 [单命令启动脚本](../runtime/pypto_dsv41_a3/company/run-orthrus-gsm8k-fixed.sh)。它在临时目录应用已通过云道短测的修复，复用短测的 Prefill 和 Decode 产物，并编译配套的 Draft 和在线更新图。默认读 `/home/work/datasets/gsm8k/{train,test}.jsonl`，可用 `GSM8K_SOURCE` 指定原始文件目录。脚本上传至 `/home/work/wangzili` 后，从同一个 16 卡任务执行 `bash /home/work/wangzili/run-orthrus-gsm8k-fixed.sh`。

默认并发为 1，每题固定生成 64 token。官方 train 的 `online_eval` 子集取 256 道题用于 AR 和在线更新对照，官方 test 取 64 道题用于 AR、初始 head 和更新后冻结 head 对照。以主模型初始化的 K16 head 开始，Verify 宽度 8，仅更新最后一层 draft Attention，使用全词表 TV loss，每 16 个投机轮次触发一次反馈采集，最多监督 7 个位置。学习率前 8 次实际更新从低到高升到 `1e-5`。

同一驻留会话先用一题独立热身。AR、固定 Draft 和带反向的 Draft 均做 greedy 对照；反向检查要求有限且非零的梯度，Adam 权重和版本保持在初始化。反向预热单独计时，首个实际更新和权重发布计入在线吞吐。`GSM8K_PREFLIGHT` 报告反向门槛，`GSM8K_FIRST_UPDATE` 报告首次实测发布。终端每 8 题打印进度，`GSM8K_ARM` 给出各组吞吐和接受率，`GSM8K_RESULT` 汇总配对比值及更新时间。详细报告保存在启动时打印的 `GSM8K_RUN` 目录。

设置 `GSM8K_LAST_LAYERS=2` 比较两层在线更新，训练题和留出题沿用同一个划分种子。`GSM8K_ADAM_READBACK=packed` 在 0.0.2 上打开梯度诊断合并回读，沿用已验证的参数布局和累加顺序。对比更新层数时，两组使用同样的回读设置。`GSM8K_RESULT` 记录实际层数和回读路径，以及反向、梯度暂存与统计、Adam 及发布的每步中位耗时。[四卡回读与两层 Adam 精度记录](validation/dsv41/pypto-a3-adam-readback-20261201.json)

`GSM8K_VERIFY_WIDTH=4` 每轮最多验证 3 个候选，K16 Draft 仍为每次更新保存 7 个教师位置。教师沿后续提交的前缀补齐，覆盖拒绝和单 token 回退。`GSM8K_TEACHER_READBACK=registered` 使镜像直写预注册教师缓冲，避免逐段 clone 和 cat。两个开关分别计入报告，`online_ms_per_output_token` 按生成 token 给出各阶段耗时。留出题的 `frozen_vs_ar_heldout` 使用同一批留出题的 AR 吞吐作为分母。

`GSM8K_DRAFT_STAGING=direct` 在现有云道镜像中启用 Draft 输入直写。真实 W8A8 的 K16 镜像与原路径逐字节相同。新版 Lib 的 Adam apply 和发布共用一张图，`apply_publish_seconds` 记录组合耗时。使用新版 Lib 时为在线更新图指定新的编译目录，以匹配新图入口。

新版单仓镜像或自建环境可直接运行研究入口。

```bash
export DATA_DIR=/workspace/orthrus-dsv41-a3/gsm8k
export GRAPH_DIR=/path/from/A3_SERVING_GRAPH_DIR
python online-speculation/scripts/prepare_dsv41_gsm8k.py --output "$DATA_DIR"
python "$STUDY" --serving-root "$SERVING_ROOT" --lib-root "$LIB_ROOT" \
  --data "$DATA_DIR" --output "$RESULTS/gsm8k.json" \
  --model-root "$CHECKPOINT" --devices "$DEVICES" --graph-dir "$GRAPH_DIR" \
  --max-model-len 512 --chunk-size 128 --prefill-moe-slab-rows 64 \
  --orthrus-head "$HEAD_DIR" --online-last-layers 1 \
  --train-count 64 --heldout-count 16 --tokens 64 \
  --online-loss tv --learning-rate 1e-5 --update-every 16 --teacher-rows 7
```

有现成的 GSM8K 原始文件时，数据脚本支持 `--source-directory`。当前实验并发为 1。在线阶段与 AR 使用相同输入，初始和冻结 head 使用相同的独立留出题。JSON 报告记录端到端吞吐、扣除同步更新时间的估算、每轮接受长度、阶段计时和更新次数。逐请求 token、对齐和更新明细在同名 JSONL。

`throughput_comparisons.online_vs_ar` 直接给出同题对照的吞吐变化与是否达到 10% 收益。判定使用包含在线更新和发布的墙钟吞吐。扣除更新时间的推算和冻结 head 在留出题上的实测分别记录。对比两次 HTTP 服务部署时，用 `benchmark_dsv41_a3_serving.py --against` 读取基线报告，按相同输入长度和并发给出吞吐变化，并严格核对请求数和 greedy token。

`phase_seconds` 还分别记录 Draft 准备、上传与绑定、整图和回读，以及 Verify 准备与上传、整图、ID 回读和提交与教师回读。子项包含在对应的大阶段耗时中。

整模长度扫描、算子逐轮和代表层的统计口径见 [性能日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md)。

## K4 冻结和四行 Verify

冻结 K4 使用 `--draft-block 4 --verify-width 4 --online-last-layers 0`。冻结 K8 可以分别搭配 4 行或 8 行 Verify。匹配训练宽度的 head 用于稳定评测，初始化 head 可用于小块功能对照。

K16 在线时可设 `--verify-width 4 --teacher-rows 3`。每轮最多生成 3 个候选，设备 Draft 图仍是 K16。对照 K16/Verify 8 时先固定有效教师行数为 3，再独立比较不同教师行数。K4/K8 在线反向仍待适配。[本轮原始数据](validation/dsv41/pypto-a3-k4-k8-20261201.json)

## K8 与 K16 冻结 head 对照

使用同一个初始化 head 和同一份留出集，将下面的命令在一个已分配的 16 卡组上执行一次。两组 Verify 都用 8 行，Draft 分别用 8 和 16 个有效位置。K8 的部分算子仍使用 16 行对齐的工作区。K8 当前只支持冻结推理，做在线实验时沿用上面的 K16 命令。按宽度训练的 head 要与导出的宽度一致。

```bash
for width in 8 16; do
  python "$STUDY" --serving-root "$SERVING_ROOT" --lib-root "$LIB_ROOT" \
    --data "$DATA_DIR" --frozen-only --output "$RESULTS/fixed-k$width.json" \
    --model-root "$CHECKPOINT" --devices "$DEVICES" --graph-dir "$GRAPH_DIR" \
    --max-model-len 512 --chunk-size 128 --prefill-moe-slab-rows 64 \
    --orthrus-head "$HEAD_DIR" --draft-block "$width" --verify-width 8 \
    --heldout-count 16 --tokens 64 || break
done
```

做短验收时可将 `--data "$DATA_DIR"` 换为 `--smoke --verify-gate`，输出用新文件名。正式对照看同题的 Draft 耗时、每轮接受长度、端到端吞吐和与 AR 的 greedy 一致性。

K16 的 embedding 和 Engram 两个输入字段为每 rank 140 KiB，之前为 1664 KiB。111 单卡用真实 checkpoint 的数据验证了 312 组 Engram 历史哈希，以及 K8/K16/K32 的主机准备和设备展开，结果逐位一致。K16 单 rank 这两个字段的上传中位数为 0.374 → 0.265 ms。该计时只覆盖输入传输。K8 的 SWA、C1A 和 C2A 在长历史、非连续物理页上通过拒绝后缀隔离检查。K8 SWA 与 Torch FP32 参考的输出最大绝对误差为 2.08e-6 以内。升级后让脚本用新目录编译，Draft 清单为 `a3-orthrus-draft-v2`。[输入验证数据](validation/dsv41/pypto-a3-compact-draft-seed.json) · [K8 缓存验证数据](validation/dsv41/pypto-a3-k8-cache-visibility.json)

此前的 Lib 23f45c5 与 Serving f9be762 使用真实 W8A8 checkpoint 与同一份初始化 head 通过了宿主启动预检。Prefill 容量为 128，上下文容量为 512。K16 last-1 校验了 33 张图的 56 个 callable，K8 四 DP 冻结复用其基模编译目录，校验了 3 张图的 3 个 callable。

## 冻结 head 的多 DP 对照

在上一节的任一 `--frozen-only` 命令加 `--frozen-concurrency 4`。一个驻留 worker 内用同一批题测试单请求 AR、单请求冻结 head、四 DP AR 和四 DP 冻结 head。比较 `ar_heldout_batched` 与 `initial_batched` 可测出相同并发下投机解码的收益。短验收用 `--smoke --verify-gate --frozen-only --frozen-concurrency 4`。报告比较逐 token greedy，并记录总体 tok/s、首 token 延迟、token 间隔 P95 和各阶段用时。HTTP 服务可用 `--max-num-seqs 4` 打开冻结 head 的逐轮批处理。在线更新仍按单活跃请求启动。

请求明细保存 prompt token 数。多 DP 对照另写同名 `.waves.jsonl`，每轮保存活跃 DP、Prefill 行、Decode 前的历史长度、实际输入行数、候选数、接受数及分段耗时。文件写入时间独立于该轮吞吐计时。

每个 DP 同时持有一个请求，空位可在一轮结束后立即补入新请求。同一轮里有 Draft 的时候，回退到逐 token Decode 的请求以一行输入进入 Verify。全部回退时直接用常规 Decode。Orthrus 的常规 Prefill 或单行 Decode 只回读 32 B 的采样记录。111 单卡单行回读与主机判定的中位数为 3.03 → 0.32 ms，输入与采样记录预先放在设备上，Python 侧使用一个 Torch 线程。在线更新的教师反馈按需回读全词表。[回读原始数据](validation/dsv41/pypto-a3-greedy-readback.json)

新版本通过了 37 个宿主测试，覆盖共享采样缓冲、教师张量在缓冲复用后仍有效、同轮四 DP、拒绝诊断、请求取消及 slot 复用。HTTP 宿主对照覆盖四个并发请求，其中两个流式、两个非流式。真实模型的 EP16 并行一致性和吞吐仍需实测。

## Greedy 采样算子

采样使用向量最大值与最早索引归约，跳过未请求的 logits 行。词表分块从 1280 扩到 5120 后，111 单卡 8 行设备窗口由 80.00 降到 62.49 μs。同批的独立阻塞调用仍约 20.8 ms。并列、FP32 极值、NaN、Inf 和非连续采样行检查通过。各版本和形状的配对结果及命令见 [优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md#2026-11-28-分块和驻留缓冲实测)。

单卡和四卡的调度对照及 C2A 提交验证见 [调度实验](ORTHRUS_DSV41_PYPTO_A3_SCHEDULE.md)。

## 直接提交版本的验证

- 单卡 910B3 使用 W8A8 checkpoint 第 2 层验证 C2A。K8/K16 的全部有效前缀、跨逻辑页和非连续物理页共 29 组，检查保留的环形状态、FP4 数据、scale 和后续输出，结果逐位一致。单层首拒绝对照的中位数由 35.31 ms 降到 16.66 ms。[原始数据](validation/dsv41/pypto-a3-prefix-c2a.json)
- 单卡修改已提交前缀之外的数百个物理缓存行，Draft 的 SWA 输出及 C1A/C2A Indexer 的 Top-K 结果逐位一致。[原始数据](validation/dsv41/pypto-a3-prefix-cache-visibility.json)
- Lib 23f45c5 的驻留 Draft SWA 直接读取已解包滑窗。K8/K16/K32 的 12 组修改尾部和配对实卡验证通过，输出与 LSE 零容差逐元素一致。DP4/TP4/EP16 的 K8 冻结和 K16 last-1 Draft 整图重新编译通过，上下文容量 512，每 DP 两个 slot。该提交的 EP16 整模吞吐待实机测量。[原始数据](validation/dsv41/pypto-a3-attention-optimization-20261129.json)
- 短 FP4 共享 bank 和 Verify host staging 各有配对记录。EP16 Draft 图编译覆盖容量 512 和 8192。[原始样本与 PMU](validation/dsv41/pypto-a3-shared-fp4-verify-20261201.json)
- 共享专家 VJP、短 Indexer 和 Verify 上传池有实机配对数据。另过 TP2 FFN 反向数值对照、EP16 图编译和 31 个宿主契约及流式用例。[本轮样本](validation/dsv41/pypto-a3-index-shared-pool-20261129.json)
- 本轮的短 Indexer、Draft 输入准备和 C2A 局部回归通过。容量 512 的 K8 冻结和容量 512/8192 的 K16 last-1 Draft 通过 EP16 编译，K16 last-4 在线图通过 EP16 编译及宿主注册。[本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json)
- 短 C1A/C2A Indexer 的 FP4 历史读取按完整 16 行 tile 搬运。K8/K16/K32 的配对输出和 LSE 逐字节一致。EP16 重编译验证覆盖上下文 512 和 8192，含 K16 last-1。详见 [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json)。
- Draft 在会话内复用上传线程。两卡 L3 的注册图像上传通过逐字节校验，新版本的 K8 冻结和 K16 last-1 Draft 图通过 EP16 重编译。在线梯度统计归约通过 10 组单卡对照、真实参数尺寸的单卡梯度准备检查和 EP16 编译。最新配套版本的 EP16 整模吞吐待实测。详见 [性能日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md)。
- 单卡验证全词表 greedy 和设备有限值标志，覆盖跨词表分块并列及 NaN、正负无穷。原版与新版本的阻塞提交中位数均约 17.18 ms。[原始数据](validation/dsv41/pypto-a3-prefix-sampler.json)
- 单卡按 `1+3+3` 行收集真实路径所用的 TV 教师反馈。拒绝行填 NaN，前缀反馈与一次性输入同一批有效行的 GPU loss 和梯度逐位一致。相对 Torch 的梯度最大绝对误差为 `2.85e-8`。[原始数据](validation/dsv41/pypto-a3-prefix-online-teacher.json)
- Lib 和 Serving 联动的 27 个宿主测试通过。512 上下文下的 Prefill、Decode、Draft 和 last-1、last-2 在线图已通过编译。使用的是 111 的兼容工具链，上公司机时按 Serving 的 `pypto.pin` 构建。

该版本的 Draft 和 Verify 走紧凑回传，验证通过后直接发布有效长度。完整词表只为在线教师反馈和精度诊断按需读取。两个前向之间仍要在主机上按候选 token 查询 Engram，整轮吞吐和 EP16 精度由公司实机 smoke 验证。
