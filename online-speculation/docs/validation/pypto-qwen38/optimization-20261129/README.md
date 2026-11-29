# 2026-11-29 Qwen3.8 验证与回滚实验

基于 Orthrus `0eabab4`、OneServing `b99e118`、PyPTO `9875278`、Simpler `c1f89ea`、PTO-ISA `418de18`、PTOAS 0.65、CANN 9.1.1。单算子实验使用单 A2 910B3 的 TP2 局部尺寸，完整模型使用同两张 A2、相同 step128 head、相同 GSM8K 请求和输出预算。预热、输入、实测耗时和逐项精度见 [总台账](../../../QWEN38_PYPTO_OPTIMIZATION_LOG.md)。

| 复测入口 | 范围 |
| --- | --- |
| `validate_qwen38_pypto_gdn_rows.py --compare-value-tile --block-rows 16 --output <new.json>` | 对物理块 16 和 32 分别运行，覆盖不同有效长度和非零历史 |
| `benchmark_qwen38_pypto_restore.py <new.json> --tune-tiles` | 三类真实形状回滚，包括两组非连续槽位和第 4 个快照位置 |
| `validate_qwen38_pypto_prefix_snapshots.py <new.json>` | 用哨兵直接检查卷积快照的写入与未写入位置，需加载配套 OneServing 补丁 |
| `benchmark_qwen38_oneserving_tp2_online.py ... --verify-restore parallel` | 原生快照加并行回滚 |
| `benchmark_qwen38_oneserving_tp2_online.py ... --verify-restore parallel --temperature 1 --lazy-sampling` | 随机采样下的并行回滚与在线更新复验 |
| `benchmark_qwen38_oneserving_tp2_online.py ... --verify-prefix-snapshots` | 仅使用严格前缀快照，采用原生回滚 |

服务复验的共同选项是 `--draft-width 8 --candidates 7 --teacher-tokens 7 --last-layers 1 --strides 16 --publish-every 4 --interleaved --interleave-ar --compact-paired-rows --compact-single-rows --draft-convolution parallel128 --gdn-valid-rows --gather-feedback --feedback-mode delayed --ring-heap-mib 512 --kv-pages 32 --tokens 32`。benchmark 还需要同一模型、head、提示和留出路径，哈希见各服务 JSON。

## 严格前缀快照

在单独的 OneServing `b99e118` checkout 上用 `git apply --check <patch>` 核对 [补丁](../../../../patches/oneserving-b99e118/orthrus-prefix-snapshots.patch) 后应用。 `--verify-prefix-snapshots` 检查加载模块是否声明支持该模式，纯 AR、prefill 和默认路径仍保留原快照模式。由于仅写入优化没有提高这轮整模吞吐，默认保留完整快照。

原生 `serving/model.py` SHA256 为 `46de8fd5eaec092aed766a910402462dc5362cbfbbf15c64cf4bc4dbabda8356`，应用后为 `c6e7dff3e577bc118aa87c473ff37b6b4b632c29c578b8b0c1a0a9cc74c0236c`。


## 并行回滚

Orthrus 给 kernel 传入本次有效控制跨度。跨度内的槽位唯一，待回滚的前缀长度在 1–4 之间，空洞用负 slot 标记。单 kernel 按 GDN layer 与 head 拆开卷积和递推状态的复制，原生快照、分页 KV 的提交和版本逻辑沿用现有路径。

独立算子的三个槽位布局均逐位通过。真实双卡服务的回滚阶段累计耗时降低 20.8%，在线整流吞吐约 23.6 tok/s。当前保留显式 `--verify-restore parallel`。此对照以 [上轮原生回滚](../optimization-20261128/serving-compact-single.json) 为同卡同配置基线。两次新路径服务的接受数、逐 token 输出、loss、梯度和发布记录一致，整套 CPU 1185 项通过。见 [并行回滚服务数据](serving-parallel-restore.json) 和 [快照服务数据](serving-prefix-snapshots.json)。

随机采样复验在同一对 A2 上运行 AR、固定起草和在线更新。在线组完成 103 轮拒绝、6 次更新和 1 次发布。起草采样及随机校验累计 14.39 秒，占在线短流耗时的 55%。这组记录覆盖随机采样下的服务功能，回滚加速的配对数据见上一段。[随机采样服务数据](serving-parallel-restore-temperature1.json)
