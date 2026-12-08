# Orthrus Qwen3.8-27B TP2 单请求 4K

## 测量条件

双 A2、TP2、单请求、固定 head、统一 P/D、同步、关闭前缀缓存，最大总上下文 4096。用同一服务进程和驻留权重切换起草程序。greedy 用固定 64 输出和跨页、跨 2048 边界的合成输入检查 AR 一致性。DeepSpec 的 GSM8K、HumanEval 和 MT-Bench 各取首条符合上下文预算的真实 prompt（MT-Bench 用首轮），用 2048 输出上限、temperature=1、top-p=1、全词表、EOS 自然停止。记录 SSE 端到端延迟、实际输入和输出 token、每轮提交数、起草与验证耗时。配对优化前后使用同一随机种子。

DeepSpec 实验报告的接受长度含主模型额外生成的 token。本测量同时保留实际接受候选数和投机轮实际提交输出数。PyPTO 原生 TP2 MTP3 的融合路径仅接收 greedy。同采样条件下的服务 baseline 是 PyPTO target-only AR。

## 4K Attention 优化

在旧版上切换两项。实际总长度 1025–2048 时复用已经舍入的 BF16 QK。全 4K 路径让 Attention 直接写到输出投影输入。跨过 2048 后仍使用原来的分段式一次扫描计算和合并顺序。

111 卡 1，单个 TP rank、16 层一串。每层 TP 局部 12 个 query heads、2 个 KV heads、head dim 256、页长 128。K8 和 K16 的物理行是 16，K32 为 32。预热 3 次后取 10 次交错计时的中位数。下表覆盖分段切换前后。全部 21 个形状的有效 BF16 输出逐位一致。

| 历史位置 | K8 计时 µs | K16 计时 µs | K32 计时 µs |
| --- | ---: | ---: | ---: |
| 1533 | 1463.3 → 1168.5 | 1468.3 → 1171.9 | 2043.3 → 1445.8 |
| 历史加起草恰好 2048 | 1568.8 → 1209.5 | 1574.9 → 1224.5 | 2267.3 → 1547.5 |
| 历史加起草恰好 2049 | 1679.6 → 1604.0 | 1691.6 → 1614.5 | 2305.8 → 2167.4 |
| 3071 | 1948.2 → 1876.7 | 1962.6 → 1893.9 | 2827.5 → 2685.1 |
| 历史加起草恰好 4096 | 2101.5 → 2029.9 | 2114.3 → 2047.1 | 3286.2 → 3140.5 |

[Attention 原始结果](kernel/attention-4k.json)

分段计算也扫了跨核流水的 1、2、3 槽。三槽相较两槽的耗时下降 0.18%–1.67%，15 个形状均逐位一致。保留两槽作为服务默认。 [分段流水原始结果](partition-slots/partition-slots.json)

## Temperature=1 全词表概率

实际 PyPTO host 环境，Torch 2.10.0+cpu、4 线程、248320 词表、BF16 logits。融合有限值检查并跳过除 1，沿用相同 FP32 softmax。40 组逐位一致，采样 token 和 RNG 状态完全相同，NaN、正负无穷仍拒绝。预热后 100 次配对 median，1 行从 2930.9 降到 2398.6 µs，4 行 11680.0 降到 9550.9 µs，8 行从 23377.2 降到 19118.8 µs。该计时只包含概率计算。

[全词表 CPU 原始结果](sampling/full-vocab.json)

## 双卡 HTTP 结果

111 卡 6、7，step160 四层后缀 head，主模型与 head 常驻。所有 52 条测量请求成功，greedy 的 5 个输入长度为 1020、1970、2049、3500、4030 token，三档优化前后都与同一服务的 target-only AR 逐 token 一致。temperature=1 的 3 条真实题上，K8 和 K16 各自优化前后生成相同 token，接受和验证轮次相同。每题输出最多 2048 token，全部在上限前遇 EOS。该表温度采样对照固定原概率计算，只切换 Attention。

| 模式 | 原版 → 4K Attention 优化 tok/s | 原版 → 优化每轮起草 ms | 实际提交 token/轮 |
| --- | ---: | ---: | ---: |
| AR temperature=1 | 15.65 | — | — |
| K8 temperature=1 | 12.57 → 12.64 | 114.61 → 113.99 | 2.32 |
| K16 temperature=1 | 12.37 → 12.36 | 116.05 → 116.09 | 2.29 |
| K8 greedy | 17.68 → 17.69 | 39.48 → 39.24 | 2.85 |
| K16 greedy | 17.37 → 17.39 | 41.59 → 41.44 | 2.82 |
| K32 greedy | 16.43 → 16.48 | 51.03 → 50.48 | 2.82 |

GSM8K 的独立概率计算 A/B 固定 4K 优化后的 K8 再切换 host 概率实现。216 个输出 token 一致，起草每轮 114.18 → 105.82 ms，吞吐 14.59 → 15.77 tok/s（+8.09%）。这一组各测一次单题，范围限于该请求。41 项 CPU 回归通过。

MT-Bench 的 K8 输出 1614 token，K16 输出 1525 token，AR 输出 1119 token。跨解码器的采样轨迹和输出长度不同，同一优化臂内部使用逐 token 比对。三题采样结果是小样本。最新 TP2 原生 MTP3 仍限制 greedy，temperature=1 表使用同卡 AR 作基线。

[HTTP 原始记录](service/111-pair67.json) · [分析摘要](service/summary.json) · [4K 实现](https://github.com/wangzili121/Qwen3.8-27B/commit/9616db43918cc37492e5ea677faac64d668cfbe9)

### 抽样实现的额外候选

同一 Torch 环境下，手写与 Torch 一致的指数竞争过程在 136 组测试中保持 token 和 RNG 一致，单次抽样 11.05 → 11.40 ms。只把抽样批量化、保留逐行概率时，2/3/4 行通过概率、固定种子 token 和 RNG 逐项检查，省约 1.7%–5.8% CPU 时间；概率和抽样一起批处理会改变部分概率末位。保留这些结果作为独立候选比较。

[指数竞争](sampling/draw-race.json) · [仅批量抽样](sampling/batch-exact-draw.json) · [批量概率与抽样](sampling/batch-full-vocab.json)

### 逆 CDF 全词表抽样

全词表分布的 FP32 softmax 和 Orthrus 的拒绝规则沿用原实现。抽样器用
FP64 累积概率加一个均匀随机数选择 token。这个选择方式改变了同 seed 的随机轨迹，单独设为
`PYPTO_FULL_VOCAB_SAMPLER=cdf`。同一抽样器和 seed 的重复测试比较输出，跨抽样器比较分布和服务速度。

词表 248320、CPU 四线程上，Torch multinomial 与逆 CDF 单次抽样中位数为
11.611 和 1.587 ms。五类分布各抽 120000 次，涵盖稀疏分布，分桶频率均落在预设容差内。
1／2／4／8 线程的配对实验中，Torch 版逆 CDF 都快于 NumPy 组合，概率输出逐位一致。
服务沿用四线程测量配置。

| 真实题自然 EOS | AR（Torch） | K8（Torch） | AR（CDF） | K8（CDF） |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 15.74 | 15.83 | 19.09 | 24.61 |
| HumanEval | 15.64 | 15.70 | 18.96 | 22.22 |
| 合计 tok/s | 15.70 | 15.77 | 19.04 | 23.54 |

以上为卡 6、7 上的候选试验，每题最多 2048 token。吞吐合计用总输出数除以总请求时间。
AR 和 K8 均走相同的抽样器，保留各自自然输出长度。CDF 下 K8 对 AR 的合计增益为 23.7%。
GSM8K 每轮起草 105.42 → 59.11 ms，验证 39.50 → 39.33 ms。HumanEval 每轮起草
105.88 → 58.93 ms，验证 40.68 → 39.90 ms。每轮起草包含全词表回传、概率计算与抽样。

[抽样分布和计时](sampling/inverse-cdf.json) · [线程及 NumPy 对照](sampling/thread-sweep.json) · [双卡抽样试验](sampling/111-cdf-pair67.json)

### 正式配置复测

同一对 A2 上使用 `cf70230` 的服务入口加载固定 head，先按
`PYPTO_FULL_VOCAB_SAMPLER=cdf` 启动，再在独立请求之间切换抽样器和是否投机。
同一组内 AR 与 K8 使用相同的抽样器、TP2、4K 上下文、固定 128-token prefill 分块和
temperature=1。输出上限 2048，三个数据集各一条请求，MT-Bench 只取首轮。12 条计时请求
全部自然结束，四组重复的 12-token 预热均可复现，42 项 CPU 测试通过。GSM8K 和
HumanEval 共八组完整输出与此前同一抽样器的候选试验逐 token 一致。

| 数据集 | AR（Torch）tok/s | K8（Torch）tok/s | AR（CDF）tok/s | K8（CDF）tok/s | 同为 CDF 时 K8 增益 | K8 实际提交 token/轮（CDF） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 15.22 | 15.05 | 18.80 | 21.84 | 16.17% | 2.83 |
| HumanEval | 15.43 | 15.36 | 18.70 | 21.51 | 15.07% | 2.53 |
| MT-Bench | 15.45 | 12.25 | 17.84 | 18.75 | 5.07% | 2.17 |
| 合计 | 15.41 | 12.92 | 18.04 | 19.43 | 7.71% | 2.28 |

合计为总输出 token 除以总请求耗时，包含 prefill 和 SSE。EOS 结束位置随解码器和抽样器而变，
CDF 时 AR/K8 的输出长度分别为 237/244、178/178、1400/1200。四层后缀 head 的
K8 平均每轮起草 110.58 → 61.93 ms，验证 39.64 → 38.85 ms。起草仍回传全词表 logits，
并在主机计算分布。主机开销和 verifier 的实际计算时间都还有优化空间。

这些结果用于比较同卡的 AR 和 Orthrus，覆盖 DeepSpec 的采样温度、输出上限和接受长度口径。
正式全题集、多轮对话和同卡 greedy MTP3 对比仍待测。上游 `e03d0f1` 原生 MTP3 仅支持
greedy，无法加入这一组 temperature=1 对照。

[正式配置原始数据](service/cdf-integrated/111-integrated.json) · [汇总](service/cdf-integrated/integrated-summary.json) · [配置实现](https://github.com/wangzili121/Qwen3.8-27B/commit/cf702309e9826679bf89e4c6a8bb3354e10c9182) · [DSpark 评测设置](https://arxiv.org/html/2607.05147v1#S4.SS1) · [DeepSpec 官方入口](https://github.com/deepseek-ai/DeepSpec/blob/005e03b81cec38b7da6399833d609ee89a2587f2/eval.py#L27-L43)
