# Orthrus-DSV4.1 PyPTO 性能日报与逐项对照

采用同事的三层统计口径。整模表看用户侧和前向阶段耗时，算子表定位本轮改动，代表层表区分 SWA、C1A/C2A 各分支与 MoE。本页索引当前 A3 实测，[优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md)保留逐轮原始数据、精度门槛和早期 resident／1122 结果。

- 延迟变动为 `(本轮 / 可比基线 - 1) × 100%`，负值表示耗时下降。加速比为 `基线 / 本轮`，大于 1 表示加速。日报的「上次」取同一配置上次的实测，另保留固定基线。
- 同行固定芯片、实际拓扑、checkpoint、head、历史与本轮输入。记录 Lib、Serving、PyPTO/runtime、图配置、预热和样本数。修改 K、容量、权重或并发时使用新的 Case。
- 整模报告墙钟和吞吐。阶段表区分设备窗口、阻塞调用、传输和冷启动。按实际 trace 记录算子累计，注明 rank、步骤数和计入的通信。并发设备的时间可重叠，分类累计和墙钟分别报告。
- 每个 Case 同时记录精度、是否采用和原始报告。融合算子按一个归属分组计入累计，并标出融合范围。未采到的数据标为「待测」，历史报告缺失的字段标为「未记录」。

## 1. 整模对照

同事的基模表用作工作负载设计参考。其 `pre_decode` 的统计边界和算子累计单位需以原始 trace 确认。当前 A3 Orthrus 的这组 EP16 整模数据待测；已有单卡和 TP4 数据见下表。

以下为首轮可比 Case，统一 DP4/TP4/EP16、W8A8、greedy、输出 8 token、B1（总并发 1）。每个配置同题比较 AR、固定 head 和开启在线更新。固定 head 记录 Draft K8/K16，在线先记录 K16 last-1。先测 128、1024、8192 三档，再补齐其余档位和总并发 4。并发 4 同时记录活跃 DP 和每 DP 请求数，在线多并发待对应入口支持后再测。

| 输入 token | batch | chunk | slab | context-capacity 起点 | AR | 固定 head | 在线 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 64 | 1 | 64 | 64 | 72 | 待测 | 待测 | 待测 |
| 128 | 1 | 128 | 64 | 136 | 待测 | 待测 | 待测 |
| 256 | 1 | 256 | 64 | 264 | 待测 | 待测 | 待测 |
| 512 | 1 | 512 | 128 | 520 | 待测 | 待测 | 待测 |
| 1024 | 1 | 1024 | 256 | 1032 | 待测 | 待测 | 待测 |
| 2048 | 1 | 2048 | 512 | 2056 | 待测 | 待测 | 待测 |
| 4096 | 1 | 4096 | 1024 | 4104 | 待测 | 待测 | 待测 |
| 8192 | 1 | 8192 | 2048 | 8200 | 待测 | 待测 | 待测 |

容量列是 `输入 + 8` 的起点。同事表中 8192 行写的是 8199，复测以实际可用位置和图清单为准。若 Verify 或 Draft 的临时块还需要额外空间，用足够的共同容量配对 AR 与 Orthrus，并记录实际值。记录实际 Draft 和 Verify 轮数，确认短输出测试确实触发了投机与更新。8-token 基准用于对齐阶段耗时。若短输出没有产生有效更新，单次更新成本在单独的长输出 Case 里记，GSM8K 以正常更新频率统计热态更新和端到端收益。

| 每次整模报告的列 | 统计范围 |
| --- | --- |
| TTFT / Prefill | TTFT 从请求开始到首 token，另列 Prefill 前向；注明 chunk 数和是否包括传输 |
| AR Decode | 首 token 之后 7 次 Decode 的累计与单步中位数；同时列首 token 后每个输出 token 的延迟 |
| Draft / Verify / Accept | 分别列每轮和累计耗时、实际次数、候选数、接受数；Accept 内的提交、回滚、重算分别记录 |
| 在线更新 | 冷启动、热更新、发布、步数、last-N、loss、有效教师行、更新/发布频率；同步开销纳入在线端到端计时 |
| 生成效果 | 每秒生成 token、每轮接受数、接受率、逐 token greedy 对照。扣除更新时间的吞吐单列为估算 |
| 版本对照 | 上次 PyPTO、本轮 PyPTO。vLLM 只填写同负载、同计时边界的可比项；AR 和 Orthrus 的额外阶段保留各自口径 |

现有 [整模实验入口](ORTHRUS_DSV41_PYPTO_A3.md)会保存逐请求与阶段墙钟的 JSON/JSONL。固定输入长度对照需记录 tokenizer 之后的真实 token 数。精确的设备算子累计和逐层分组来自单独的设备 profiling，同一轮保存调用次数、rank 与 trace。

## 2. 每轮算子对照

### Packed 输入打包和 MoE 权重视图，2026-12-06

| 项目 | 配置 | 计时 | 上次 | 本轮 | 较上次 | 精度 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Verify 输入 | 61 ARM，容量 16384，1 DP 宽度 4 | 宿主 μs | 856.81 | 796.41 | −7.0% | 输入逐字节一致 |
| Verify 输入 | 同上，1 DP 宽度 8 | 宿主 μs | 959.91 | 872.95 | −9.1% | 输入逐字节一致 |
| Verify 输入 | 同上，2 DP 各 8+1 行 | 宿主 μs | 2291.73 | 1908.43 | −16.7% | 输入逐字节一致 |
| Verify 输入 | 同上，4 DP 各 16 行 | 宿主 μs | 4825.96 | 4298.75 | −10.9% | 输入逐字节一致 |
| Routed expert 权重视图 | Mac ARM，DP4/TP4/EP16，K16、last-1 | 宿主 μs | 123.334 | 3.875 | −96.9% | 句柄、地址和偏移一致 |
| Routed expert dInput 融合 | 61 单卡，L5 专家 247，7/16 有效行，真实 W8A8 | 阻塞 ms | 18.150 | 18.193 | +0.24% | 两类梯度逐位一致，撤回候选 |

Verify 使用合成 Embedding 和 Engram 行，计时截至输入准备。MoE 视图基准使用模拟句柄，设备工作量由单独的实卡实验检验。[配置和原始样本](validation/dsv41/pypto-a3-packed-metadata-moe-bindings-20261206.json)

### 在线反向截止层和 Draft 采样，2026-12-05

| 项目 | 配置 | 计时 | 上次 | 本轮 | 较上次 | 精度 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Attention post VJP | 单卡、K16、7 有效行，真实 mHC 权重 | 阻塞 ms | 18.708 | 18.350 | −1.9% | Wo 梯度逐位一致 |
| Attention post VJP | 单卡、K32、7 有效行，真实 mHC 权重 | 阻塞 ms | 22.878 | 21.595 | −5.6% | Wo 梯度逐位一致 |
| Attention post VJP | 实卡 TP4、K16、7 有效行，合成 mHC 权重 | 阻塞 ms | 23.330 | 23.347 | +0.07% | 四卡 Wo 梯度逐位一致 |
| Draft 物理页表 | K16、容量 16384，真实 W8A8 | 宿主 ms | 1.697 | 1.653 | −2.6% | 完整镜像逐字节一致 |
| Draft 采样 | K16、4 DP、4 候选、7 教师行 | 宿主 μs | 189.69 | 77.20 | −59.3% | token 和非有限值检查一致 |

Draft 采样计时从宿主取采样缓冲到 token 列表，传输使用 memcpy 夹具。K4/K8/K32 的 Draft、四卡和 QKV 候选的逐项记录见 [优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md) 和 [原始样本](validation/dsv41/pypto-a3-backward-boundary-draft-readback-20261205.json)。

### Verify 和在线 Attention 反向，2026-12-05

| 项目 | 配置 | 计时 | 上次 | 本轮 | 较上次 | 精度 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Verify 页索引＋Engram | 1 请求、宽度 4、容量 16384 | 宿主 ms | 2.221 | 1.987 | −10.56% | 全输入逐字节一致 |
| Verify 页索引＋Engram | 1 请求、宽度 8、容量 16384 | 宿主 ms | 2.676 | 2.433 | −9.09% | 全输入逐字节一致 |
| Verify 页索引＋Engram | 2 DP，各 8+1 行、容量 16384 | 宿主 ms | 7.618 | 6.946 | −8.82% | 全输入逐字节一致 |
| Verify 页索引＋Engram | 4 DP，各 16 行、容量 16384 | 宿主 ms | 14.538 | 13.538 | −6.88% | 全输入逐字节一致 |
| Engram 哈希 | 3 行、历史 16368 | 宿主 μs | 296.5 | 207.0 | −30.2% | 哈希与续写逐位一致 |
| Attention 反向控制上传＋VJP | 单卡、C1A、K16、7 教师行、anchor 397 | 阻塞 ms | 20.397 | 18.760 | −8.03% | 三类梯度逐位一致 |
| Attention 反向控制上传＋VJP | 单卡、C1A、K32、7 教师行、anchor 397 | 阻塞 ms | 21.355 | 19.677 | −7.86% | 三类梯度逐位一致 |

111 使用同一 W8A8 checkpoint 和 910B3 工具链。逐形状、SWA／C2A 及未采用的 Adam 候选见 [优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md) 和 [原始样本](validation/dsv41/pypto-a3-verify-engram-vjp-20261205.json)。

下列为当前 A3 已有的配对实测。每一行用同一形状、同一计时范围算变化。分开测的基线独立保留。多形状的全部原始记录可从右列打开。

| 算子 / 阶段 | Case | 计时范围与单位 | 可比基线 | 本轮 | 延迟变动 | 精度或状态对照 | 结论与证据 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Draft 双向 SWA / QK+PV | 单卡 K8，anchor 0 | 设备 μs | 69.030 | 67.930 | -1.59% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K8，anchor 19 | 设备 μs | 72.070 | 70.900 | -1.62% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K8，anchor 128 | 设备 μs | 71.060 | 69.960 | -1.55% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K8，anchor 257 | 设备 μs | 70.579 | 70.169 | -0.58% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K16，anchor 0 | 设备 μs | 70.120 | 69.390 | -1.04% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K16，anchor 19 | 设备 μs | 73.800 | 73.300 | -0.68% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K16，anchor 128 | 设备 μs | 72.230 | 71.430 | -1.11% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K16，anchor 257 | 设备 μs | 72.740 | 72.109 | -0.87% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K32，anchor 0 | 设备 μs | 71.520 | 69.970 | -2.17% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K32，anchor 19 | 设备 μs | 74.530 | 73.800 | -0.98% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K32，anchor 128 | 设备 μs | 73.380 | 72.260 | -1.53% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Draft 双向 SWA / QK+PV | 单卡 K32，anchor 257 | 设备 μs | 73.350 | 72.419 | -1.27% | 输出 / LSE 零容差一致 | 采用 23f45c5 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Greedy 词表归约 | 单卡 8/16 行，词表 129280，tile 1280→5120 | 设备 μs | 80.000 | 62.490 | -21.89% | ID / 有限性标志一致 | 采用 012554f / [样本](validation/dsv41/pypto-a3-greedy-tile-sweep.json) |
| Accept C2A 缓存提交 | 单卡 L2，K8，anchor 31，保留 1 行 | 阻塞 ms | 35.312 | 16.663 | -52.81% | FP4 / scale / ring / 续跑逐位一致 | 采用 23d8520 / [样本](validation/dsv41/pypto-a3-prefix-c2a.json) |
| Draft 输入上传 | 四卡 TP4，K16，容量 16384 | 传输墙钟 ms | 3.933 | 1.596 | -59.43% | 逐字节一致 | 采用 / [样本](validation/dsv41/pypto-a3-draft-upload-registered-l3-4card.json) |
| 紧凑采样回读 | 四卡，4 owner，各 8 行 | 传输墙钟 ms | 3.703 | 0.744 | -79.90% | 逐字节一致 | 采用 / [样本](validation/dsv41/pypto-a3-sampled-readback-registered-l3-4card.json) |
| Verify 教师 logits 回读 | 单卡，7 行，词表 129280，Torch 1 线程 | 传输墙钟 ms | 7.654 | 2.914 | -61.93% | 逐字节一致 | 采用 / [样本](validation/dsv41/pypto-a3-teacher-readback-registered.json) |
| TV loss VJP | 单卡 1/16 行，词表 129280 | 设备 μs | 900.870 | 700.760 | -22.21% | 基线逐位一致，FP64 梯度差 0.00e+00 | 采用 c8f4dbe / [样本](validation/dsv41/pypto-a3-online-loss-reduction.json) |
| TV loss VJP | 单卡 7/16 行，词表 129280 | 设备 μs | 902.740 | 702.790 | -22.15% | 基线逐位一致，FP64 梯度差 1.24e-05 | 采用 c8f4dbe / [样本](validation/dsv41/pypto-a3-online-loss-reduction.json) |
| TV loss VJP | 单卡 15/16 行，词表 129280 | 设备 μs | 904.790 | 705.160 | -22.06% | 基线逐位一致，FP64 梯度差 3.75e-06 | 采用 c8f4dbe / [样本](validation/dsv41/pypto-a3-online-loss-reduction.json) |
| KL loss VJP | 单卡 1/16 行，词表 129280 | 设备 μs | 573.660 | 416.520 | -27.39% | 基线逐位一致，FP64 梯度差 3.11e-18 | 采用 c8f4dbe / [样本](validation/dsv41/pypto-a3-online-loss-reduction.json) |
| KL loss VJP | 单卡 7/16 行，词表 129280 | 设备 μs | 575.580 | 418.190 | -27.34% | 基线逐位一致，FP64 梯度差 6.80e-05 | 采用 c8f4dbe / [样本](validation/dsv41/pypto-a3-online-loss-reduction.json) |
| KL loss VJP | 单卡 15/16 行，词表 129280 | 设备 μs | 577.330 | 419.720 | -27.30% | 基线逐位一致，FP64 梯度差 2.77e-05 | 采用 c8f4dbe / [样本](validation/dsv41/pypto-a3-online-loss-reduction.json) |
| Attention VJP / 掩码直读 | 单卡 L39，K16，教师 7 行，SWA 73 行，Top-K 混合 | 阻塞 ms | 28.309 | 28.906 | +2.11% | 梯度逐位一致 | 保留基线 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Attention VJP / 掩码直读 | 单卡 L39，K32，教师 7 行，SWA 73 行，Top-K 混合 | 阻塞 ms | 26.836 | 26.566 | -1.00% | 梯度逐位一致 | 保留基线 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Attention VJP / 历史整块复用 | 单卡 L39，K16，教师 7 行，SWA 73 行，Top-K 混合 | 阻塞 ms | 16.553 | 16.550 | -0.02% | 相对 FP64 L2 ≤ 5.26e-6 | 保留基线 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| Attention VJP / 历史整块复用 | 单卡 L39，K32，教师 7 行，SWA 73 行，Top-K 混合 | 阻塞 ms | 26.699 | 26.733 | +0.13% | 相对 FP64 L2 ≤ 5.26e-6 | 保留基线 / [样本](validation/dsv41/pypto-a3-attention-optimization-20261129.json) |
| W8A8 路由专家 VJP / 梯度缩放 | 单卡 L39，专家 0，1/16 行 | 阻塞 ms | 18.178 | 18.110 | -0.37% | 梯度逐字节一致，参考相对 L2 ≤ 0.2323% | 保留基线 / [样本](validation/dsv41/pypto-a3-expert-vjp-scale-20261129.json) |
| W8A8 路由专家 VJP / 梯度缩放 | 单卡 L39，专家 247，7/16 行 | 阻塞 ms | 17.893 | 17.745 | -0.83% | 梯度逐字节一致，参考相对 L2 ≤ 0.2442% | 保留基线 / [样本](validation/dsv41/pypto-a3-expert-vjp-scale-20261129.json) |
| W8A8 路由专家 VJP / 梯度缩放 | 单卡 L39，专家 247，16/16 行 | 阻塞 ms | 19.194 | 19.231 | +0.19% | 梯度逐字节一致，参考相对 L2 ≤ 0.2203% | 保留基线 / [样本](validation/dsv41/pypto-a3-expert-vjp-scale-20261129.json) |
| Wo-A/B 反向共用梯度拆分 | 单卡 L39，K16，1 有效行 | 阻塞 ms | 20.820 | 20.646 | -0.83% | 梯度逐字节一致，FP64 L2 ≤ 3.50e-6 | 保留基线 / [原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json) |
| Wo-A/B 反向共用梯度拆分 | 单卡 L39，K16，7 有效行 | 阻塞 ms | 20.788 | 20.664 | -0.60% | 梯度逐字节一致，FP64 L2 ≤ 3.50e-6 | 保留基线 / [原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json) |
| Wo-A/B 反向共用梯度拆分 | 单卡 L39，K16，16 有效行 | 阻塞 ms | 21.431 | 21.162 | -1.26% | 梯度逐字节一致，FP64 L2 ≤ 3.50e-6 | 保留基线 / [原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json) |
| Wo-A/B 反向共用梯度拆分 | 单卡 L39，K32，1 有效行 | 阻塞 ms | 24.687 | 24.796 | +0.44% | 梯度逐字节一致，FP64 L2 ≤ 3.50e-6 | 保留基线 / [原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json) |
| Wo-A/B 反向共用梯度拆分 | 单卡 L39，K32，7 有效行 | 阻塞 ms | 24.375 | 24.416 | +0.17% | 梯度逐字节一致，FP64 L2 ≤ 3.50e-6 | 保留基线 / [原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json) |
| Wo-A/B 反向共用梯度拆分 | 单卡 L39，K32，32 有效行 | 阻塞 ms | 25.913 | 25.475 | -1.69% | 梯度逐字节一致，FP64 L2 ≤ 3.50e-6 | 保留基线 / [原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json) |
| Draft 上传线程池 | L3 两卡，K8，容量 512 | 传输墙钟 ms | 1.024 | 0.648 | -36.71% | 驻留图像逐字节一致 | 采用 6ddcb8c / [逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json) |
| Draft 上传线程池 | L3 两卡，K8，容量 16384 | 传输墙钟 ms | 1.073 | 0.891 | -16.93% | 驻留图像逐字节一致 | 采用 6ddcb8c / [逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json) |
| Draft 上传线程池 | L3 两卡，K16，容量 512 | 传输墙钟 ms | 1.043 | 0.886 | -15.03% | 驻留图像逐字节一致 | 采用 6ddcb8c / [逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json) |
| Draft 上传线程池 | L3 两卡，K16，容量 16384 | 传输墙钟 ms | 1.054 | 0.794 | -24.61% | 驻留图像逐字节一致 | 采用 6ddcb8c / [逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json) |
| Draft 上传线程池 | L3 两卡，K32，容量 512 | 传输墙钟 ms | 1.067 | 0.836 | -21.66% | 驻留图像逐字节一致 | 采用 6ddcb8c / [逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json) |
| Draft 上传线程池 | L3 两卡，K32，容量 16384 | 传输墙钟 ms | 1.056 | 0.807 | -23.65% | 驻留图像逐字节一致 | 采用 6ddcb8c / [逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 1×8，分组 64 行 | 设备 μs | 44.430 | 37.120 | -16.45% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 32×8，分组 64 行 | 设备 μs | 58.720 | 37.389 | -36.33% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 35×8，分组 64 行 | 设备 μs | 60.679 | 37.600 | -38.04% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 40×8，分组 64 行 | 设备 μs | 61.690 | 37.790 | -38.74% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 63×8，分组 64 行 | 设备 μs | 73.820 | 38.340 | -48.06% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 64×8，分组 64 行 | 设备 μs | 72.780 | 38.470 | -47.14% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 65×8，分组 64 行 | 设备 μs | 75.800 | 38.220 | -49.58% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 2048×8，分组 64 行 | 设备 μs | 95.460 | 47.549 | -50.19% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 2240×8，分组 64 行 | 设备 μs | 95.030 | 48.870 | -48.57% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| 在线梯度统计归约 | 单卡 FP32 2560×8，分组 64 行 | 设备 μs | 99.370 | 48.880 | -50.81% | 有限输入逐位一致，NaN/Inf 标志一致 | 采用 9feedd8 / [逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json) |
| FP4 解包 / 跳过整段填零 | 单卡 K16，离散 73 行/查询 | 设备 μs | 146.42 | 147.12 | +0.48% | 输出与 LSE 逐字节一致 | 保留基线 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 跳过整段填零 | 单卡 K16，离散 512 行/查询 | 设备 μs | 142.07 | 142.76 | +0.49% | 输出与 LSE 逐字节一致 | 保留基线 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 运行时检测连续 tile | 单卡 K16，离散 73 行/查询 | 设备 μs | 146.90 | 145.90 | -0.68% | 输出与 LSE 逐字节一致 | 保留基线 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 运行时检测连续 tile | 单卡 K16，离散 512 行/查询 | 设备 μs | 143.07 | 145.66 | +1.81% | 输出与 LSE 逐字节一致 | 保留基线 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 运行时检测连续 tile | 单卡 K16，页内连续 73 行/查询 | 设备 μs | 145.52 | 146.50 | +0.67% | 输出与 LSE 逐字节一致 | 保留基线 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 运行时检测连续 tile | 单卡 K16，页内连续 512 行/查询 | 设备 μs | 144.28 | 138.58 | -3.95% | 输出与 LSE 逐字节一致 | 保留基线 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K8，页内连续 0 行/查询 | 设备 μs | 73.05 | 72.73 | -0.44% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K8，页内连续 1 行/查询 | 设备 μs | 108.59 | 107.92 | -0.62% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K8，页内连续 73 行/查询 | 设备 μs | 98.81 | 98.33 | -0.49% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K8，页内连续 混合 0–511 行/查询 | 设备 μs | 95.98 | 92.28 | -3.85% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K8，页内连续 512 行/查询 | 设备 μs | 102.22 | 98.49 | -3.65% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K16，页内连续 0 行/查询 | 设备 μs | 92.13 | 91.23 | -0.98% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K16，页内连续 1 行/查询 | 设备 μs | 165.80 | 165.93 | +0.08% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K16，页内连续 73 行/查询 | 设备 μs | 147.01 | 147.43 | +0.29% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K16，页内连续 混合 0–511 行/查询 | 设备 μs | 139.48 | 132.24 | -5.19% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K16，页内连续 512 行/查询 | 设备 μs | 144.35 | 135.90 | -5.85% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K32，页内连续 0 行/查询 | 设备 μs | 125.85 | 125.59 | -0.21% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K32，页内连续 1 行/查询 | 设备 μs | 277.35 | 277.74 | +0.14% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K32，页内连续 73 行/查询 | 设备 μs | 239.78 | 239.98 | +0.08% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K32，页内连续 混合 0–511 行/查询 | 设备 μs | 219.82 | 205.43 | -6.55% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |
| FP4 解包 / 短 Indexer 已知顺序 | 单卡 K32，页内连续 512 行/查询 | 设备 μs | 231.55 | 215.01 | -7.14% | 输出与 LSE 逐字节一致 | 采用 / [逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json) |

### 2026-12-03 TV 反向与捕获绑定

| 算子或阶段 | 用例 | 计时口径 | 上次 | 本轮 | 变动 | 精度 | 原始数据 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| TV VJP | 全词表 129280、7 个教师位置、FP32 logits | 910B3 设备 μs | 705.04 | 416.27 | −41.0% | 峰值梯度误差 ≤0.250%，无效行全零 | [原始计时](validation/dsv41/pypto-a3-tv-saturated-20261203.json) |
| TV VJP | 同上 | 910B3 阻塞调用 ms | 17.50 | 17.22 | −1.6% | 同上 | [原始计时](validation/dsv41/pypto-a3-tv-saturated-20261203.json) |
| Draft 捕获 | K16 last-1、DP4/TP4/EP16 | 仅 Python 参数绑定 μs | 150.181 | 1.280 | −99.1% | 设备地址、rank 与形状一致 | [原始计时](validation/dsv41/pypto-a3-draft-capture-binding-20261203.json) |

### 2026-12-01 Draft 固定输入与 CPU Engram 查表

Draft 每轮只查询 anchor 的 embedding。会话创建时准备 mask embedding 和固定的 mHC 输入，K8/K16/K32 另准备一行 n-gram 完全由 mask 构成的 Engram 结果。每轮只查受当前前缀影响的行，并让 C1A/C2A 共用一次物理页表检查。K4 的四行 Engram 都可能依赖前缀。在线采集和普通 Draft 使用同一份 staging 逻辑。

111 使用真实 W8A8 checkpoint 的 embedding/Engram 表，单线程 CPU，两个交替请求，覆盖空前缀、滑窗和压缩页边界、接近容量上限的位置及非连续物理页。每配置 22 次预热、110 对计时。以下是完整 CPU 输入组装的中位数，两个版本共用同一个 Engram 实现。会话初始化、H2D 和设备执行在计时窗外。

| K | 容量 | 基线 μs | 本轮 μs | 延迟变动 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 512 | 1843.0 | 1799.6 | -2.36% |
| 4 | 16384 | 1839.6 | 1800.4 | -2.13% |
| 8 | 512 | 1955.2 | 1835.9 | -6.10% |
| 8 | 16384 | 1940.4 | 1819.7 | -6.22% |
| 16 | 512 | 1969.5 | 1843.1 | -6.42% |
| 16 | 16384 | 1919.1 | 1805.5 | -5.92% |
| 32 | 512 | 1921.0 | 1798.3 | -6.39% |
| 32 | 16384 | 1977.2 | 1850.9 | -6.39% |

八组组装镜像逐字节一致，保留的请求历史一致。生产哈希配合合成表的独立对照加速 2.6%–10.0%，预先准备查表输出的独立对照加速 8.5%–12.2%。Engram 本身缩短少量行的去重判断，并跳过会被整块覆盖的清零。合成表上的生产哈希和反量化对照覆盖 35 种组合，2–8 行降低 5.7%–11.4%，包含重复 ID 和补齐容量 16 的配置。111 又用真实 W8A8 表复测这 35 种组合。历史为 4097 token，每组 15 次预热和 80 对计时。实际 2–8 行降低 5.1%–9.8%，0–1 行基本持平，16 行降低 1.0%–2.0%，128 行降低 2.4%–5.4%。结果和补零逐字节一致。这些计时窗口有重叠。

Lib 25 项和 Serving 26 项宿主用例通过。EP16 的 K4/K8 冻结和 K16/K32 last-1 型图通过编译和清单检查。111 单卡以真实权重通过 312 个哈希检查及 K8/K16/K32 Draft seed 设备回归，seed 输出逐字节一致。EP16 整模阶段耗时和端到端收益待实测。

[逐配置及每轮样本](validation/dsv41/pypto-a3-draft-engram-host-20261201.json)

### 2026-12-01 Adam 梯度诊断合并回读

固定的 A3 运行时通过 `copy_stacked_from` 从每个 TP rank 回读一次驻留诊断缓冲。反向各参数仍调用原有梯度暂存图。范数和有限性标志按参数写入各自的 64 B 对齐位置，在完整后缀反向结束后一起读回，继续按上一版顺序在主机上归并。检测到非有限梯度时保留学习器版本，跳过 Adam 更新及权重发布。

| 配置 | D2H 次数（原路径 → 合并） | 诊断 payload（原路径 → 合并） | 验证 |
| --- | ---: | ---: | --- |
| TP1，last-2 | 28 → 1 | 896 → 1792 B | 宿主契约 |
| TP4，last-1 | 38 → 4 | 1216 → 3584 B | 由每层 7 个参数的布局计算 |
| TP4，last-2 | 76 → 4 | 2432 → 7168 B | 宿主契约 |
| TP4，last-4 | 152 → 4 | 4864 → 14336 B | 由每层 7 个参数的布局计算 |

上表记录调用次数与传输量。上线前还需要测量整轮更新时间。Lib `e6872fe` 通过 25 项 Lib 宿主契约、26 项 Serving 测试和 18 张 Adam EP16 图编译。宿主测试覆盖 TP1/TP4 正常更新、基线的 FP32 范数计算顺序、拒绝非有限梯度及发布顺序。SIM 对照完成编译，启动设备模拟 worker 时超时。61 的单卡回读基准通过编译，设备初始化返回 507899，随后检查无空闲卡。复测用 `benchmark_dsv41_a3_adam_readback.py`，按同卡交替比较逐参数回读和合并回读。

本轮还实现了路由专家反向和多 DP 的 Draft/Verify 紧凑 D2H 候选。反向候选把重复的 scale 和 BF16 转换移到矩阵分块外，K16/K32 EP16 编译通过。多 DP 候选把采样 ID 回读放到独立的注册主机切片。资源检查时 111 的 SSH 不可达，167 和 61 无空闲卡，两处均保留现有生产实现。

#### 111 恢复后的四卡复测

合成诊断记录复现生产的每个参数槽、rank 与 payload。两版在同一驻留 worker 上配对，每组预热 6 次、计时 60 对。耗时覆盖阻塞回读，不包含生成这些记录的设备图和主机范数归约。

| TP4 | 原逐参数回读 ms | 合并回读 ms | 延迟变动 | 精度 |
| --- | ---: | ---: | ---: | --- |
| last-1 | 32.26 | 3.70 | −88.5% | 逐字节一致 |
| last-2 | 66.55 | 3.80 | −94.3% | 逐字节一致 |
| last-4 | 141.51 | 3.95 | −97.2% | 逐字节一致 |

另用 TP4、last-2 两层合成参数检查完整 Adam 和发布。两版各用独立驻留 worker，版本轨迹为 1、2、2、3，梯度范数与 clip 系数完全一致。NaN 梯度跳过更新及发布，采样的发布权重对 Torch 最大绝对差为 9.32e-10。

路由专家反向候选在 111 单卡使用第 39 层真实 W8A8 矩阵。16 行容量，预热 8 次、计时 80 对。1、7、16 有效行分别为 17.928→17.762、17.762→17.599、17.697→17.554 ms，阻塞耗时下降 0.8%–0.9%。每次配对的输入梯度和路由权重梯度逐字节一致。对 Torch 的最大相对 L2 为 0.2443%，在该算子原有 0.6% 门槛内。预缩放需要额外临时缓冲，本轮保留现有实现。[反向逐轮样本](validation/dsv41/pypto-a3-routed-gradient-prescale-20261201.json)

Serving 的多 owner 并行紧凑回读在 111 四卡复测。读相同的注册缓冲、检查全部 token ID 和标记，每配置预热 12 次、计时 120 对。2 owner 从 406.1–406.4 μs 增至 445.8–445.9 μs，4 owner 的延迟变动在 ±1.2% 内。数据逐字节一致，仍使用顺序回读。

[配置和验证记录](validation/dsv41/pypto-a3-adam-readback-20261201.json)

### 2026-12-01 Verify 行索引与在线采集上传

Verify 的请求已经完成 admission，因此按已校验的物理页表一次算出滑窗和写入行。C2A 使用同一物理页表的前缀，只为完整 token 对发布压缩行。Decode 镜像所需的 FP32 embedding 在填充时直接转换。Prefill 沿用旧路径。以下是 111 上 Torch 单线程的主机对照，固定 16 行 Decode 容量和 2 个槽位，每组预热 24 次，采样 240 对。Embedding 与 Engram 用固定、真实形状的替代数据。计时覆盖完整输入组装，未计 H2D 或整图执行。

| 活跃 DP | 每 DP 输入行 | 容量 512 μs | 容量 8192 μs | 容量 16384 μs |
| ---: | --- | ---: | ---: | ---: |
| 1 | 4 | 1576.9 → 1026.8 | 1575.8 → 1019.4 | 1571.8 → 1012.7 |
| 1 | 8 | 1730.1 → 1161.1 | 1747.4 → 1186.2 | 1721.4 → 1166.3 |
| 2 | 8、1 | 3661.6 → 2591.0 | 3732.9 → 2645.9 | 3977.3 → 2851.1 |
| 4 | 各 16 | 7266.0 → 5161.5 | 7340.7 → 5257.0 | 7732.5 → 5538.9 |

12 组 Verify 输入和 3 组 Prefill 对照逐字节一致。Verify 输入准备耗时降低 28.3%–35.6%。单独更换索引逻辑降低 24.6%–29.4%，随后直接填充 FP32 padding 又减少 1.4%–9.2%。宿主对照补测空输入、滑窗边界、C2A 偶数行和非连续物理页。

在线 Draft 采集把已经注册的 owner 镜像直接上传到 capture bank，随同 TP peer 的上传等待。单卡测 owner 分量，K16/K32、容量 512/16384，预热 5 次、配对 50 次，输出逐字节一致。每轮 owner 由两次 H2D 降为一次，省 157184–165376 B。此段只在采集训练反馈的轮次执行。

| Draft | 容量 512 μs | 容量 16384 μs |
| --- | ---: | ---: |
| K16 | 681.98 → 346.27 | 689.04 → 343.97 |
| K32 | 694.62 → 346.29 | 909.15 → 462.00 |

反向另测 FFN mHC 投影转置的权重 tile 搬运。用 W8A8 checkpoint 第 36、39 层 mHC 参数，K16/K32、有效监督 1、7 或满块。单行读入 24 个权重行的方案在 6 组与旧实现逐字节一致，FP64 autograd 的最大相对 L2 低于 1.8e-7。K16 设备窗口 676.46/710.24/755.97 → 676.31/691.73/717.37 μs，阻塞调用耗时没有稳定下降，保留原实现。

两个 token 共用权重 tile 的候选通过 K16 EP16 编译。用相同的真实权重切片在 167 上更换空闲卡复测，设备初始化均返回 507899，本轮没有采用该候选。

Lib `08991f2` 通过 23 项 Lib 宿主契约与 26 项 Serving 测试。四卡上传复测在运行时初始化阶段返回 507899，上传收益以单个 owner 的实卡分量为准。16 卡整模、在线更新端到端收益待同负载实测。

[配对样本和配置](validation/dsv41/pypto-a3-verify-capture-20261201.json)

### 2026-12-01 Draft SWA 布局融合与 Serving 输入打包

在 Draft 的压缩 Attention 归并任务内，直接将按 head 排列的 SWA 输出读到片上 tile。K8/K16/K32 可省掉独立的布局重排任务和中间全局内存写回。下面是 111 上 A3 910B3 单卡的**设备窗口**，每组 5 次预热、18 对样本，TP rank 内 16 头、head dim 512、8 个物理页、FP4 Top-K 512。短历史共用解包 bank，每个 query 的有效选中长度为 0/1/31/127/128/129/257/512。基线 Lib `222e807`。同一行列出满 512 个选中行的中位数，以及全部选中长度的变化范围。

| Draft | 512 行设备 μs（基线 → 候选） | 8 组延迟变化 | 采用 |
| --- | ---: | ---: | --- |
| K4 | 74.53 → 75.17 | +0.5% 至 +3.3% | 保留原布局 |
| K8 | 88.96 → 85.34 | −5.2% 至 −2.9% | 采用 |
| K16 | 116.40 → 104.17 | −10.7% 至 −6.5% | 采用 |
| K32 | 173.76 → 144.40 | −16.9% 至 −14.3% | 采用 |

32 组 Attention 和 LSE 对基线逐字节一致。对 Torch FP64 计算参考，两个输出的最大绝对误差分别为 1.10e-7、9.54e-7，验收仍为 `atol=1e-5`、`rtol=1.3e-6`。原始数据还记录单卡阻塞调用。在整图中，实际收益按部署的 K、有效历史和 Draft 关键路径计算。

逐 query 离散选择另测 0、1、73、512 行和混合有效长度，5 次预热、14 对样本，汇总如下。20 组输出和 LSE 逐字节一致，对 FP64 参考的最大绝对误差为 1.17e-7、9.54e-7。

| Draft | 512 个离散行设备 μs | 5 组延迟变化 |
| --- | ---: | ---: |
| K4，保持独立布局 | 81.29 → 81.62 | −2.1% 至 +0.4% |
| K8 | 107.19 → 103.50 | −3.4% 至 −1.8% |
| K16 | 155.83 → 147.37 | −5.4% 至 −2.5% |
| K32 | 258.04 → 228.67 | −12.7% 至 −6.5% |

Serving 侧每个 Draft 请求的 TP 输入镜像只填一次，将公共字段复制到 owner，再设置该 rank 的 logits 行号。主机实测包含 RoPE 切片、C1A/C2A 页表、滑窗元数据和两份完整注册镜像准备。真实形状的 embedding 和 Engram 输出预先生成。Torch 单线程，单 DP，24 次预热、1200 对样本。位置覆盖空历史、页边界和近满容量。

| Draft | 容量 512 主机 μs | 容量 16384 主机 μs | 延迟变化范围 |
| --- | ---: | ---: | ---: |
| K4 | 574.01 → 489.56 | 597.86 → 512.91 | −14.7% 至 −14.2% |
| K8 | 566.18 → 482.74 | 633.33 → 541.35 | −14.7% 至 −14.5% |
| K16 | 614.13 → 517.36 | 617.88 → 527.66 | −15.8% 至 −14.6% |
| K32 | 616.99 → 526.04 | 627.32 → 537.55 | −14.7% 至 −14.3% |

8 组输入镜像逐字节一致。Verify 同轮也测了两种镜像批量填充，覆盖容量 512/8192/16384、活跃 DP 1/2/4、输入 1/7/16 行。整张复制在 27 组均回退，逐字段广播在 21 组回退，均保留原实现。在线反向沿用上一轮的路径。配套提交 Lib `761df85` 通过 K4/K8 冻结和 K16/K32 last-1 的 EP16 整图编译及清单检查，并通过 47 个 Lib 和 Serving 宿主契约。端到端比较按同题、同并发和严格 greedy 对齐报告，`online_vs_ar` 的 10% 判定包含更新和发布的墙钟开销。真实 W8A8 EP16 吞吐待测。

[配对样本和配置](validation/dsv41/pypto-a3-swa-layout-draft-staging-20261201.json)

### 2026-12-01 在线教师反馈直接回读与 QKV 调优

在线 Serving 在 worker 启动前注册一块训练反馈专用的 FP32 主机内存。Verify 把已提交的教师行直接回读到各自偏移，更新时沿用全词表有限性检查，再从同一块内存上传。7 行缓冲占 3,619,840 B。实测包含 D2H、教师保留、有限性检查及 H2D，覆盖一次取回、分轮补齐与提前结束。单卡 910B3、词表 129280、一个 DP owner，预热 5 次、配对 36 次，全部上传内容逐字节一致。

| Case | 原路径（ms） | 直写（ms） | 延迟变化 | 证据 |
| --- | ---: | ---: | ---: | --- |
| 1 个教师行 | 3.404 | 1.468 | −56.9% | [逐次样本](validation/dsv41/pypto-a3-direct-teacher-20261201.json) |
| 7 行一次收完 | 15.989 | 6.847 | −57.2% | [逐次样本](validation/dsv41/pypto-a3-direct-teacher-20261201.json) |
| 7 行按 1+3+3 收集 | 18.754 | 7.293 | −61.1% | [逐次样本](validation/dsv41/pypto-a3-direct-teacher-20261201.json) |
| 提前结束，目标 7 行，实际 3+2 行 | 13.942 | 5.224 | −62.5% | [逐次样本](validation/dsv41/pypto-a3-direct-teacher-20261201.json) |

47 项 Packed 与 Serving 合同测试覆盖正常 Verify、修正前缀续收、单行回退和发布。表中结果只描述反馈搬运，生成图与 online step 的精度及吞吐需要单机 EP16 实测。

| QKV 反向 Case | 基线设备 μs | 四头调度设备 μs | 延迟变化 | 精度 |
| --- | ---: | ---: | ---: | --- |
| K16，有效 7 行 | 1094.080 | 1056.050 | −3.48% | 输入和参数梯度逐字节一致 |
| K32，有效 1 行 | 1309.430 | 1197.330 | −8.56% | 输入和参数梯度逐字节一致 |
| K32，有效 7 行 | 1292.960 | 1221.370 | −5.54% | 输入和参数梯度逐字节一致 |
| K32，有效 32 行 | 1363.330 | 1263.810 | −7.30% | 输入和参数梯度逐字节一致 |

反向用真实 checkpoint 的第 39 层本地投影分片，K16/K32 各测 1/7/满行，预热 5 次并计时 16 次。与 Torch FP64 autograd 相比最大相对 L2 误差为 `3.42e-6`。八头组相比四头在 K32 上没有稳定收益。保留四头组，TP4/EP16 两档均通过编译。正向对照真实第 0/39 层，覆盖 K4/K8/K16/K32 和两档容量。宽 GEMM tile 的耗时变化为 −4.55% 到 +12.37%，窄 Q-A/KV tile 慢 11.75%–14.25%。原地 Q RoPE 和 KV RMSNorm/RoPE 融合在已执行的档位变化小于 2%，保持原正向实现。KV 融合容量 32 的复测在设备初始化时退出。[QKV 逐次样本和精度](validation/dsv41/pypto-a3-qkv-tuning-20261201.json)

### 2026-12-01 SWA 输出投影、FFN Post 反向与 Verify 输入准备

SWA 输出的 head-major 排布进入 Wo 时，把多个 head 的 BF16 转换和散写合并到一个任务。K4/K8 使用四头，K16/K32 使用八头。设备测试固定 16 头/卡、头维 512，使用真实 W8A8 checkpoint 第 0 层的 rank 0 BF16 Wo 权重。同一输入下覆盖关闭留存和写入第二个 tape slot，旧核与候选交替，预热 5 轮、计时 24 轮。先在 111 对照四头与原单头方案，再在 61 上用相同输入对照八头与四头。

| 路径 | Case | 计时范围 | 基线 | 本轮 | 延迟变化 | 精度与证据 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| SWA 布局转换 + Wo | K4，关闭留存 | 设备 μs | 125.049 | 115.590 | −7.57% | 与旧核逐字节一致，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| SWA 布局转换 + Wo | K8，关闭留存 | 设备 μs | 142.120 | 118.719 | −16.46% | 与旧核逐字节一致，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| SWA 布局转换 + Wo | K16，关闭留存，单头 → 四头 | 设备 μs | 173.580 | 126.740 | −26.98% | 与旧核逐字节一致，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| SWA 布局转换 + Wo | K32，开启留存，单头 → 四头 | 设备 μs | 254.409 | 162.020 | −36.31% | 输出和留存张量逐字节一致，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| SWA 布局转换 + Wo | K16，关闭留存，四头 → 八头 | 设备 μs | 127.019 | 118.280 | −6.88% | 与四头版逐字节一致，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| SWA 布局转换 + Wo | K32，开启留存，四头 → 八头 | 设备 μs | 164.650 | 147.350 | −10.51% | 输出和留存张量逐字节一致，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| FFN mHC Post VJP | K16，last-4，1 个有效教师行 | 设备 μs | 66.840 | 62.690 | −6.21% | 梯度逐字节一致，无效行清零，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| FFN mHC Post VJP | K16，last-4，7 个有效教师行 | 设备 μs | 68.150 | 66.210 | −2.85% | 梯度逐字节一致，无效行清零，[样本](validation/dsv41/pypto-a3-wo-ffn-post-20261201.json) |
| Verify 输入准备 | 512 容量，1 DP，4 行 | 主机 μs | 1783.558 | 1695.398 | −4.94% | 所有字段与采样顺序一致，[样本](validation/dsv41/pypto-a3-packed-verify-inputs-20261201.json) |
| Verify 输入准备 | 16384 容量，4 DP，每 DP 16 行 | 主机 μs | 8998.850 | 8196.299 | −8.92% | 所有字段与采样顺序一致，[样本](validation/dsv41/pypto-a3-packed-verify-inputs-20261201.json) |

Wo 对 Torch 参考通过原 BF16 容差，最大绝对误差为 `0.00390625`。投影数字覆盖 SWA 排布转换、逆 RoPE 与两级 Wo GEMM。Verify 复用页表槽位、消除 Decode 不读取的第二份元数据，并避免先拼接只有一个张量的 Engram 列表。主机样本覆盖 512、8192 和 16384 三档容量、1/2/4 个活跃 DP，以及会跨页的请求。用固定 embedding/Engram 输入测相同的生产组装逻辑，预热 10 次并交替计时 90 次。18 项 Packed 合同测试通过。

FFN Post 测了一个分段读入候选、一个把两种梯度串在同一任务内的候选，以及在同次 dispatch 内独立并行的数据和系数梯度候选。生产版只在 K16 使用独立并行，K32 保留两次调度。最终两种块宽都覆盖 1/7/满行和 last-4 的不同 tape slot，梯度与基线逐字节一致。K16 满 16 行约慢 0.3%。FFN Post 的最终对照在 61 的 910B3、CANN 9.2 上执行，整图和 K16/K32 反向的 EP16 编译在 111 的 CANN 9.0 环境通过。

最后给基线和候选分别绑定独立设备输出缓冲，复验 K16/K32 Wo 的留存开关和 K16 FFN Post 的缩短教师行。输出及 tape 仍逐字节一致。Verify 主机的 15 个配置也通过独立的逐字节复验。

### 2026-12-01 压缩历史调度、归一化反向与 Verify 回读

在 111 的 910B3 上配对执行同一份输入。反向固定隐藏维 5120、四路 mHC、16 行 LM head 梯度输入，分别改变 Draft 输出块宽与有效教师行数。每个算子臂预热 5 次并交替计时 30 次，统计设备窗口中位数。Serving 的主机配对模拟相同的紧凑回读拷贝，每臂预热 50 次并计时 200 次，统计 Python 解包链路墙钟。

| 路径 | Case | 计时范围 | 基线 | 本轮 | 延迟变动 | 精度与证据 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Draft FP4 解包 + 稀疏 Attention | K4，设备写入长度，128 历史行 | 设备 μs | 68.960 | 66.820 | −3.10% | 输出及 LSE 逐字节一致，[样本](validation/dsv41/pypto-a3-compressed-schedule-20261201.json) |
| Draft FP4 解包 + 稀疏 Attention | K4，设备写入长度，512 历史行 | 设备 μs | 76.570 | 77.030 | +0.60% | 输出及 LSE 逐字节一致，[样本](validation/dsv41/pypto-a3-compressed-schedule-20261201.json) |
| RMSNorm + mHC VJP | K8，7 行 | 设备 μs | 61.960 | 52.300 | −15.59% | 有效梯度逐字节一致，[样本](validation/dsv41/pypto-a3-final-vjp-fused-20261201.json) |
| RMSNorm + mHC VJP | K16，7 行 | 设备 μs | 62.520 | 55.340 | −11.48% | 有效梯度逐字节一致，[样本](validation/dsv41/pypto-a3-final-vjp-fused-20261201.json) |
| RMSNorm + mHC VJP | K32，7 行 | 设备 μs | 66.170 | 59.450 | −10.16% | 有效梯度逐字节一致，[样本](validation/dsv41/pypto-a3-final-vjp-fused-20261201.json) |
| 跨层 Attention 输入 VJP | K16，last-4，tape slot 2 | 设备 μs | 64.039 | 56.320 | −12.05% | 包含残差梯度，输出逐字节一致，[样本](validation/dsv41/pypto-a3-final-vjp-fused-20261201.json) |
| 跨层 Attention 输入 VJP | K32，last-4，tape slot 2 | 设备 μs | 75.400 | 64.320 | −14.69% | 包含残差梯度，输出逐字节一致，[样本](validation/dsv41/pypto-a3-final-vjp-fused-20261201.json) |
| Verify 采样结果主机解包 | 4 个逻辑 owner，各 8 行 | 主机 μs | 206.536 | 95.385 | −53.82% | token 和顺序完全一致，非有限结果仍报错，[样本](validation/dsv41/pypto-a3-sampled-unpack-20261201.json) |

K8 末端反向用旧 K16 的相同有效行作数值与性能参考。三个块宽的无效梯度全部清零。末端梯度对 Torch FP64 参考的最大绝对误差为 stream `9.54e-7`、pre-mix `3.98e-5`。首次候选只削减调度行，融合候选进一步消除 RMSNorm 到 mHC 反向间的 FP32 临时缓冲，两个版本的逐次样本都保留。EP16 末端反向与 last-4 跨层 Attention 输入反向编译通过。跨层实卡测了 tape slot 0、2、3，包含非零残差梯度，并通过 Torch FP64 参考。本轮 K8 设备验证覆盖末端反向子图。

压缩历史固定 16 头/卡、head dim 512、每分段 128 行，覆盖有效长度 0、1、31、127、128、129、257、512。K4 采用共享前缀按分段调度，设备写入长度的子图里节省短前缀空任务。K8、K16、K32 的候选在 512 行回退，生产图继续使用原调度。样本保留 token 优先、分段优先和双路径候选的完整矩阵。所有候选都逐字节对照旧核，同时通过 `atol=1e-5`、`rtol=1.3e-6` 的 Torch FP64 参考检查。

在线反馈未收齐时，Serving 的单 token Decode 使用设备采样并读回对应教师行，省去主机全词表 `isfinite` 和 `argmax`。近历史边界的反馈连续性、greedy token、更新与发布均经调度测试覆盖。表中 Verify 结果只包含主机解包，实际 D2H 和整轮耗时另测。

### 2026-12-01 K4 / K8 档位

压缩 Attention 以真实 A3 设备窗口计时，K4 和 K8 在同一张卡依次测量，每个宽度各 5 次预热、30 对样本。两个宽度的共享历史分别对照该宽度下的逐 query 解包，再与各自的 FP64 golden 比较。C2A 样本每个宽度分别比较直接提交和日志重放，两个宽度之间无交错计时。[本轮原始数据](validation/dsv41/pypto-a3-k4-k8-20261201.json)

| 路径 | 输入 | 口径 | K4 | K8 | 精度 |
| --- | --- | --- | ---: | ---: | --- |
| 压缩 Attention 与共享 FP4 历史 | 0 行 | 设备 μs | 63.480 | 70.590 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 1 行 | 设备 μs | 67.290 | 76.560 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 31 行 | 设备 μs | 66.420 | 75.000 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 127 行 | 设备 μs | 66.910 | 75.570 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 128 行 | 设备 μs | 66.850 | 75.090 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 129 行 | 设备 μs | 69.420 | 78.670 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 257 行 | 设备 μs | 72.480 | 78.950 | 各自与其基线逐字节一致 |
| 压缩 Attention 与共享 FP4 历史 | 512 行 | 设备 μs | 74.620 | 80.390 | 各自与其基线逐字节一致 |

| 路径 | 输入 | 口径 | 日志重放 | 直接提交 | 精度 |
| --- | --- | --- | ---: | ---: | --- |
| Verify/Accept C2A 单层 | K4，anchor 31，提交 1 行 | 主机阻塞 ms | 51.135 | 24.313 | 12 组状态与续跑逐位一致 |
| Verify/Accept C2A 单层 | K8，anchor 31，提交 1 行 | 主机阻塞 ms | 40.512 | 19.123 | 24 组状态与续跑逐位一致 |

整图 K4 容量 512/8192 及 K8 容量 512 通过 EP16 编译、manifest 和宿主 callable 注册。K4 的 SWA 使用 8 行 softmax 工作区，归并时用 4 行 tile，有效 query 和候选仍按 K4。单卡验证含空/短/长滑窗、长/短 C1A/C2A 以及拒绝后缀隔离。当前 SWA 的 Torch golden 使用 FP64 点积和 softmax，保留原误差阈值。[本轮原始数据](validation/dsv41/pypto-a3-k4-k8-20261201.json)

K8 last-1 编译探针覆盖 10 个反向入口。Loss、LM head、FFN post/input/mHC 和 Attention post 通过。末端 Norm 仍读 16 行，Wo、双向 Attention 和 QKV 有小形状编译限制。当前在线用 K16 Draft 可选择 4 行 Verify 与 3 行教师。整模 TTFT、投机轮吞吐、接受数及更新耗时留待 EP16 同负载对照。[本轮原始数据](validation/dsv41/pypto-a3-k4-k8-20261201.json)

### 2026-12-01 复用 Draft 短 FP4 历史和 Verify 主机张量

单卡每组 5 次预热和 45 对样本。单请求有序前缀每个压缩 KV group 只解包一次，K16 的 BF16 bank 从 8 MiB 缩至 0.5 MiB。长上下文有逐 query 的 Top-K，保持独立选择。Verify 的主机对照每组 10 次预热和 120 对样本，覆盖容量 512/8192/16384、1/2/4 个活跃 DP 和 1/7/16 行，测量范围为字段准备与复制。[原始样本与 PMU](validation/dsv41/pypto-a3-shared-fp4-verify-20261201.json)

| 算子或阶段 | Case | 口径 | 基线 | 本次 | 延迟变化 | 精度 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Draft FP4 历史 + 压缩 Attention | K8，历史 0 行 | 设备 μs | 73.700 | 71.360 | -3.18% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 1 行 | 设备 μs | 108.160 | 75.400 | -30.29% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 31 行 | 设备 μs | 94.300 | 74.179 | -21.34% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 127 行 | 设备 μs | 95.400 | 75.560 | -20.80% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 128 行 | 设备 μs | 90.900 | 74.380 | -18.17% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 129 行 | 设备 μs | 109.960 | 76.900 | -30.07% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 257 行 | 设备 μs | 112.240 | 79.620 | -29.06% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K8，历史 512 行 | 设备 μs | 98.679 | 81.619 | -17.29% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 0 行 | 设备 μs | 90.720 | 87.540 | -3.51% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 1 行 | 设备 μs | 164.240 | 93.580 | -43.02% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 31 行 | 设备 μs | 134.859 | 92.600 | -31.34% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 127 行 | 设备 μs | 135.540 | 93.160 | -31.27% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 128 行 | 设备 μs | 127.240 | 92.640 | -27.19% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 129 行 | 设备 μs | 171.020 | 97.880 | -42.77% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 257 行 | 设备 μs | 172.880 | 100.920 | -41.62% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K16，历史 512 行 | 设备 μs | 136.340 | 101.140 | -25.82% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 0 行 | 设备 μs | 128.080 | 119.900 | -6.39% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 1 行 | 设备 μs | 276.219 | 126.740 | -54.12% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 31 行 | 设备 μs | 216.320 | 127.160 | -41.22% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 127 行 | 设备 μs | 216.320 | 127.899 | -40.88% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 128 行 | 设备 μs | 197.540 | 127.560 | -35.43% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 129 行 | 设备 μs | 286.900 | 134.180 | -53.23% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 257 行 | 设备 μs | 290.340 | 141.040 | -51.42% | 输出和 LSE 逐字节一致 |
| Draft FP4 历史 + 压缩 Attention | K32，历史 512 行 | 设备 μs | 214.360 | 141.880 | -33.81% | 输出和 LSE 逐字节一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 1，1 行/DP | 四线程主机 μs | 550.686 | 397.821 | -27.76% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 1，7 行/DP | 四线程主机 μs | 557.406 | 402.175 | -27.85% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 1，16 行/DP | 四线程主机 μs | 573.026 | 422.971 | -26.19% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 2，1 行/DP | 四线程主机 μs | 1141.572 | 827.711 | -27.49% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 2，7 行/DP | 四线程主机 μs | 1108.872 | 816.731 | -26.35% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 2，16 行/DP | 四线程主机 μs | 1123.122 | 817.221 | -27.24% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 4，1 行/DP | 四线程主机 μs | 2258.048 | 1594.228 | -29.40% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 4，7 行/DP | 四线程主机 μs | 2209.199 | 1592.338 | -27.92% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 512，活跃 DP 4，16 行/DP | 四线程主机 μs | 2134.573 | 1512.223 | -29.16% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 1，1 行/DP | 四线程主机 μs | 509.115 | 371.211 | -27.09% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 1，7 行/DP | 四线程主机 μs | 490.460 | 366.611 | -25.25% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 1，16 行/DP | 四线程主机 μs | 485.586 | 363.711 | -25.10% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 2，1 行/DP | 四线程主机 μs | 980.002 | 705.246 | -28.04% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 2，7 行/DP | 四线程主机 μs | 1027.357 | 726.031 | -29.33% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 2，16 行/DP | 四线程主机 μs | 1031.917 | 732.376 | -29.03% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 4，1 行/DP | 四线程主机 μs | 2020.958 | 1402.282 | -30.61% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 4，7 行/DP | 四线程主机 μs | 2002.363 | 1389.862 | -30.59% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 8192，活跃 DP 4，16 行/DP | 四线程主机 μs | 1891.838 | 1312.617 | -30.62% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 1，1 行/DP | 四线程主机 μs | 507.111 | 364.111 | -28.20% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 1，7 行/DP | 四线程主机 μs | 500.716 | 359.921 | -28.12% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 1，16 行/DP | 四线程主机 μs | 501.621 | 360.765 | -28.08% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 2，1 行/DP | 四线程主机 μs | 904.082 | 623.531 | -31.03% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 2，7 行/DP | 四线程主机 μs | 954.776 | 682.626 | -28.50% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 2，16 行/DP | 四线程主机 μs | 955.457 | 682.981 | -28.52% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 4，1 行/DP | 四线程主机 μs | 2014.603 | 1528.108 | -24.15% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 4，7 行/DP | 四线程主机 μs | 2044.068 | 1543.897 | -24.47% | x_hc 一致 |
| Verify 输入 staging | 容量 16，上下文 16384，活跃 DP 4，16 行/DP | 四线程主机 μs | 2011.798 | 1410.823 | -29.87% | x_hc 一致 |

独立 PMU 采集选 K16 / 512 行历史。解包的累计核周期从 2,414,327 降至 391,913，基线的 Vector busy 为 65.8%，MTE2 busy 为 14.5%。这组数据支持优先消除重复解包工作。剩余 Attention Cube busy 约 7.6%，该口径包含核内等待和其他指令，整段墙钟见上表。PMU 百分比只用于诊断。[原始样本与 PMU](validation/dsv41/pypto-a3-shared-fp4-verify-20261201.json)

已验证 31 个宿主/流式用例、三组 EP16 Draft 编译及 manifest、四组模拟 HTTP streaming 流量和精确 token 对照。真正的 EP16 Serving 负载和在线更新吞吐待运行固定矩阵。

### 2026-11-29 共享专家反向、短 Indexer 和 Verify 上传

共享专家 VJP 和短 Indexer 取单卡设备窗口中位数，分别预热 5 次并交替采 35、50 对样本。共享专家使用真实 W8A8 第 36/39 层，保留反向 Matmul 前的 BF16 边界。K256 在同卡配对中变化 −0.59% 至 +1.39%，保留 K128。Verify 复用会话上传池，双卡测两 rank 同时上传的主机墙钟，预热 8 次并交替采 80 对。[本轮样本](validation/dsv41/pypto-a3-index-shared-pool-20261129.json)

| 算子或阶段 | Case | 计时口径 | 基线 | 本次 | 延迟变化 | 精度 | 决定 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 共享专家 VJP | L39，容量 16，有效 1 行，H5120 / I2304 | 设备 μs | 2225.880 | 2066.940 | -7.14% | 逐字节一致，Torch 相对 L2 0.2262% | 采用 |
| 共享专家 VJP | L39，容量 16，有效 2 行，H5120 / I2304 | 设备 μs | 2231.660 | 2051.840 | -8.06% | 逐字节一致，Torch 相对 L2 0.2068% | 采用 |
| 共享专家 VJP | L39，容量 16，有效 7 行，H5120 / I2304 | 设备 μs | 2223.580 | 2046.580 | -7.96% | 逐字节一致，Torch 相对 L2 0.2055% | 采用 |
| 共享专家 VJP | L39，容量 16，有效 16 行，H5120 / I2304 | 设备 μs | 2232.399 | 2060.660 | -7.69% | 逐字节一致，Torch 相对 L2 0.2066% | 采用 |
| 共享专家 VJP | L36，容量 16，有效 7 行，H5120 / I2304 | 设备 μs | 2227.660 | 2055.600 | -7.72% | 逐字节一致，Torch 相对 L2 0.2292% | 采用 |
| 共享专家 VJP | L39，容量 32，有效 1 行，H5120 / I2304 | 设备 μs | 4041.480 | 3691.620 | -8.66% | 逐字节一致，Torch 相对 L2 0.2198% | 采用 |
| 共享专家 VJP | L39，容量 32，有效 2 行，H5120 / I2304 | 设备 μs | 4058.540 | 3707.080 | -8.66% | 逐字节一致，Torch 相对 L2 0.2096% | 采用 |
| 共享专家 VJP | L39，容量 32，有效 7 行，H5120 / I2304 | 设备 μs | 4045.180 | 3706.839 | -8.36% | 逐字节一致，Torch 相对 L2 0.2163% | 采用 |
| 共享专家 VJP | L39，容量 32，有效 32 行，H5120 / I2304 | 设备 μs | 4051.600 | 3699.819 | -8.68% | 逐字节一致，Torch 相对 L2 0.2144% | 采用 |
| 共享专家 VJP | L36，容量 32，有效 7 行，H5120 / I2304 | 设备 μs | 4049.700 | 3674.560 | -9.26% | 逐字节一致，Torch 相对 L2 0.1975% | 采用 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 16，有效 1 行 | 设备 μs | 2071.219 | 2065.399 | -0.28% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 16，有效 2 行 | 设备 μs | 2070.779 | 2064.460 | -0.31% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 16，有效 7 行 | 设备 μs | 2083.960 | 2082.280 | -0.08% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 16，有效 16 行 | 设备 μs | 2077.020 | 2075.900 | -0.05% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L36，容量 16，有效 7 行 | 设备 μs | 2061.260 | 2076.199 | +0.72% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 32，有效 1 行 | 设备 μs | 3746.760 | 3724.500 | -0.59% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 32，有效 2 行 | 设备 μs | 3728.460 | 3720.760 | -0.21% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 32，有效 7 行 | 设备 μs | 3702.720 | 3754.319 | +1.39% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L39，容量 32，有效 32 行 | 设备 μs | 3737.620 | 3740.080 | +0.07% | 逐字节一致 | 保留 K128 |
| 共享专家 VJP，K tile 128 / 256 | L36，容量 32，有效 7 行 | 设备 μs | 3719.160 | 3732.319 | +0.35% | 逐字节一致 | 保留 K128 |
| Draft 短 Indexer | K8，C1A，容量 512，anchor 0，0 行 | 设备 μs | 47.410 | 42.950 | -9.41% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C1A，容量 512，anchor 129，129 行 | 设备 μs | 47.290 | 43.080 | -8.90% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C1A，容量 512，anchor 397，397 行 | 设备 μs | 47.580 | 43.290 | -9.02% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C1A，容量 512，anchor 512，512 行 | 设备 μs | 47.240 | 43.120 | -8.72% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C1A，容量 512，混合长度，含未分配页 | 设备 μs | 47.450 | 43.490 | -8.35% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C2A，容量 512，anchor 0，0 行 | 设备 μs | 47.240 | 43.010 | -8.95% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C2A，容量 512，anchor 129，64 行 | 设备 μs | 47.490 | 43.200 | -9.03% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C2A，容量 512，anchor 397，198 行 | 设备 μs | 47.190 | 43.340 | -8.16% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C2A，容量 512，anchor 512，256 行 | 设备 μs | 47.060 | 43.230 | -8.14% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K8，C2A，容量 512，混合长度，含未分配页 | 设备 μs | 47.420 | 42.910 | -9.51% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C1A，容量 512，anchor 0，0 行 | 设备 μs | 51.980 | 46.080 | -11.35% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C1A，容量 512，anchor 129，129 行 | 设备 μs | 51.840 | 46.020 | -11.23% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C1A，容量 512，anchor 397，397 行 | 设备 μs | 51.610 | 46.530 | -9.84% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C1A，容量 512，anchor 512，512 行 | 设备 μs | 51.749 | 46.040 | -11.03% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C1A，容量 512，混合长度，含未分配页 | 设备 μs | 51.420 | 46.130 | -10.29% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C2A，容量 512，anchor 0，0 行 | 设备 μs | 52.180 | 45.890 | -12.05% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C2A，容量 512，anchor 129，64 行 | 设备 μs | 51.670 | 45.800 | -11.36% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C2A，容量 512，anchor 397，198 行 | 设备 μs | 51.750 | 46.220 | -10.69% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C2A，容量 512，anchor 512，256 行 | 设备 μs | 52.120 | 45.970 | -11.80% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K16，C2A，容量 512，混合长度，含未分配页 | 设备 μs | 51.829 | 45.800 | -11.63% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C1A，容量 512，anchor 0，0 行 | 设备 μs | 57.170 | 50.069 | -12.42% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C1A，容量 512，anchor 129，129 行 | 设备 μs | 56.899 | 50.810 | -10.70% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C1A，容量 512，anchor 397，397 行 | 设备 μs | 57.490 | 50.770 | -11.69% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C1A，容量 512，anchor 512，512 行 | 设备 μs | 57.050 | 50.960 | -10.67% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C1A，容量 512，混合长度，含未分配页 | 设备 μs | 57.330 | 50.680 | -11.60% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C2A，容量 512，anchor 0，0 行 | 设备 μs | 56.420 | 49.690 | -11.93% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C2A，容量 512，anchor 129，64 行 | 设备 μs | 56.780 | 49.859 | -12.19% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C2A，容量 512，anchor 397，198 行 | 设备 μs | 56.440 | 49.740 | -11.87% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C2A，容量 512，anchor 512，256 行 | 设备 μs | 56.960 | 49.700 | -12.75% | 物理行、长度、bias 逐字节一致 | 采用 |
| Draft 短 Indexer | K32，C2A，容量 512，混合长度，含未分配页 | 设备 μs | 56.660 | 49.450 | -12.73% | 物理行、长度、bias 逐字节一致 | 采用 |
| Verify / Decode 输入上传 | 容量 16，context 512，2 slots，1717760 B/rank | 双卡主机 μs | 1656.673 | 1199.742 | -27.58% | 所有上传镜像逐字节一致 | 采用 |
| Verify / Decode 输入上传 | 容量 16，context 16384，2 slots，1718272 B/rank | 双卡主机 μs | 1837.053 | 1386.993 | -24.50% | 所有上传镜像逐字节一致 | 采用 |

A3 FFN 输入反向另有 TP2 实机数值对照，覆盖共享专家、Router、TP 回传和 Norm，以及真实路由专家的派发、反向和返回。K16 last-4 FFN 反向通过 EP16 编译及宿主注册。Draft 整图通过 EP16 编译和 manifest 校验，覆盖 K8 冻结 / 512、K16 last-1 / 512 和 K16 last-1 / 8192。模型吞吐与 Accept 整阶段留待 EP16 实跑。[本轮样本](validation/dsv41/pypto-a3-index-shared-pool-20261129.json)

### 2026-11-29 全流程复测进度

本轮同时检查 Draft、Verify/Accept、在线反向和 Serving。下表记录本轮的逐项配对结果。采集清单另列编译覆盖与待测项。

| 算子或阶段 | Case | 口径 | 基线 | 本次 | 延迟变化 | 精度 | 结果及证据 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Draft 短 Indexer | K8，C1A，anchor 0，有效 0 行 | 设备 μs | 47.250 | 47.030 | -0.47% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C1A，anchor 129，有效 129 行 | 设备 μs | 47.549 | 46.970 | -1.22% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C1A，anchor 397，有效 397 行 | 设备 μs | 47.360 | 47.030 | -0.70% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C1A，anchor 512，有效 512 行 | 设备 μs | 47.570 | 47.270 | -0.63% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C2A，anchor 0，有效 0 行 | 设备 μs | 47.220 | 46.960 | -0.55% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C2A，anchor 129，有效 64 行 | 设备 μs | 47.010 | 46.849 | -0.34% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C2A，anchor 397，有效 198 行 | 设备 μs | 47.170 | 47.040 | -0.28% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K8，C2A，anchor 512，有效 256 行 | 设备 μs | 47.450 | 47.190 | -0.55% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C1A，anchor 0，有效 0 行 | 设备 μs | 53.020 | 53.080 | +0.11% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C1A，anchor 129，有效 129 行 | 设备 μs | 53.060 | 53.020 | -0.08% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C1A，anchor 397，有效 397 行 | 设备 μs | 52.990 | 52.640 | -0.66% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C1A，anchor 512，有效 512 行 | 设备 μs | 53.029 | 52.830 | -0.38% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C2A，anchor 0，有效 0 行 | 设备 μs | 52.890 | 52.609 | -0.53% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C2A，anchor 129，有效 64 行 | 设备 μs | 52.760 | 52.710 | -0.09% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C2A，anchor 397，有效 198 行 | 设备 μs | 53.200 | 52.650 | -1.03% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K16，C2A，anchor 512，有效 256 行 | 设备 μs | 53.029 | 52.510 | -0.98% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C1A，anchor 0，有效 0 行 | 设备 μs | 59.240 | 58.580 | -1.11% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C1A，anchor 129，有效 129 行 | 设备 μs | 59.590 | 58.320 | -2.13% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C1A，anchor 397，有效 397 行 | 设备 μs | 59.610 | 58.849 | -1.28% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C1A，anchor 512，有效 512 行 | 设备 μs | 59.459 | 58.620 | -1.41% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C2A，anchor 0，有效 0 行 | 设备 μs | 59.130 | 58.420 | -1.20% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C2A，anchor 129，有效 64 行 | 设备 μs | 59.309 | 58.410 | -1.52% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C2A，anchor 397，有效 198 行 | 设备 μs | 58.940 | 58.370 | -0.97% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 短 Indexer | K32，C2A，anchor 512，有效 256 行 | 设备 μs | 59.349 | 58.230 | -1.89% | 页行号 / 长度 / bias 一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| QKV 反向 | K16，7 教师行，L39 单 rank | 阻塞 ms | 23.889 | 23.896 | +0.03% | 参数梯度 / dInput 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| QKV 反向 | K16，1 教师行，L39 单 rank | 阻塞 ms | 24.888 | 25.295 | +1.64% | 参数梯度 / dInput 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| QKV 反向 | K16，16 教师行，L39 单 rank | 阻塞 ms | 24.579 | 24.359 | -0.90% | 参数梯度 / dInput 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| QKV 反向 | K32，7 教师行，L39 单 rank | 阻塞 ms | 21.266 | 21.267 | +0.01% | 参数梯度 / dInput 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| QKV 反向 | K32，1 教师行，L39 单 rank | 阻塞 ms | 21.063 | 21.059 | -0.02% | 参数梯度 / dInput 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| QKV 反向 | K32，32 教师行，L39 单 rank | 阻塞 ms | 20.644 | 20.490 | -0.74% | 参数梯度 / dInput 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K16，16 教师行，滑窗 128 行，压缩选择 512 行上限 | 阻塞 ms | 22.839 | 22.884 | +0.20% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K16，7 教师行，滑窗 73 行，压缩选择 512 行上限 | 阻塞 ms | 22.767 | 22.646 | -0.53% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K16，1 教师行，滑窗 0 行，压缩选择 0 行上限 | 阻塞 ms | 22.242 | 22.277 | +0.16% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K16，7 教师行，滑窗 128 行，压缩选择 512 行上限 | 阻塞 ms | 22.168 | 22.148 | -0.09% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K16，7 教师行，滑窗 73 行，压缩选择 128 行上限 | 阻塞 ms | 22.013 | 21.989 | -0.11% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K32，32 教师行，滑窗 128 行，压缩选择 512 行上限 | 阻塞 ms | 25.263 | 25.337 | +0.29% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K32，7 教师行，滑窗 73 行，压缩选择 512 行上限 | 阻塞 ms | 25.334 | 25.383 | +0.20% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K32，1 教师行，滑窗 0 行，压缩选择 0 行上限 | 阻塞 ms | 25.381 | 25.275 | -0.41% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K32，7 教师行，滑窗 128 行，压缩选择 512 行上限 | 阻塞 ms | 25.213 | 25.320 | +0.42% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| 双向 Attention 反向 | K32，7 教师行，滑窗 73 行，压缩选择 128 行上限 | 阻塞 ms | 25.590 | 25.402 | -0.74% | dQ / dKV / dSink 逐字节一致 | 保留基线 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 输入准备 | K8，上下文容量 512，六种位置 | 主机 μs | 664.786 | 631.471 | -5.01% | 整个上传镜像逐字节一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 输入准备 | K8，上下文容量 16384，六种位置 | 主机 μs | 677.287 | 632.381 | -6.63% | 整个上传镜像逐字节一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 输入准备 | K16，上下文容量 512，六种位置 | 主机 μs | 609.466 | 577.966 | -5.17% | 整个上传镜像逐字节一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 输入准备 | K16，上下文容量 16384，六种位置 | 主机 μs | 661.411 | 609.961 | -7.78% | 整个上传镜像逐字节一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 输入准备 | K32，上下文容量 512，六种位置 | 主机 μs | 642.406 | 604.456 | -5.91% | 整个上传镜像逐字节一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Draft 输入准备 | K32，上下文容量 16384，六种位置 | 主机 μs | 674.596 | 622.036 | -7.79% | 整个上传镜像逐字节一致 | 采用 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |
| Verify / Accept C2A | 单卡第 2 层，K8，anchor 31，提交 1 行 | 阻塞 ms | 38.562 | 18.266 | -52.63% | 29 组状态和续跑零容差一致 | 现版复测 / [本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json) |

Draft 整图通过 EP16 编译和 manifest 校验，覆盖 K8 冻结 / 512、K16 last-1 / 512 和 K16 last-1 / 8192。K16 last-4 的反向和优化器入口共 31 张图、54 个 callable，通过 EP16 编译及宿主注册，覆盖 loss、LM head、末端 Norm/mHC、FFN 和 Attention 各边界、QKV/Wo、MoE/EP 与 Adam。编译结果单列，芯片上的阶段耗时仍按逐项采集清单记录。[本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json)

### 日报填表

每轮更新下面的逐项采集清单，覆盖 Draft、Verify/Accept、在线反向及 Serving。每项写明候选、配对结果、精度和采用决定，只有编译或功能证据的分项填入对应状态。同一个日期内如有多次候选，分别用提交号或源码指纹标识。固定参考、上次和本次都写绝对值，同时写明单位和阶段。有上次同口径样本时计算「较上次」，有相同边界和形状的 vLLM 样本时填写参考列。原始报告随当日记录保留。

| 日期 / 提交 | Case / 阶段 | 算子或分组 | 统计范围 / 单位 | vLLM | 固定 PyPTO 基线 | 上次 PyPTO | 本次 PyPTO | 较上次 | 调用数 / 样本数 | 精度 / 证据 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |

### 逐项采集清单

每个分项有自己的计数和用例。列表中的「历史」均指早期 resident／1122，详细配置与样本见[优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md)。

| 路径 | 分项 | 当前 A3 计时覆盖 | 本轮状态 |
| --- | --- | --- | --- |
| Draft 正向 | 输入 embedding / Engram / staging | 紧凑上传有配对；Engram lookup 和图内展开独立计时待测 | 整份 staging 镜像配对；lookup 数据预先准备 |
| Draft 正向 | Attention mHC Pre | 当前 A3 独立计时待测 | 本轮未独立实测 |
| Draft 正向 | Q-A/KV、Q-B 投影 | 有历史验证；当前 A3 独立计时待测 | 本轮未独立实测 |
| Draft 正向 | Q/KV RMSNorm、RoPE | 有历史验证；当前 A3 独立计时待测 | 本轮未独立实测 |
| Draft 正向 | MXFP8 滑窗解包和双向 SWA | K8/K16/K32 有配对；K4/K8 有实卡精度回归 | K4 整图已编译；整图内分项计时待测 |
| Draft 正向 | C1A Indexer Top-K / Reindex | K8 历史可见性验证通过；当前 A3 分项计时待测 | 短分支新实测；长 Top-K 待复测 |
| Draft 正向 | C2A Indexer Top-K | K8 历史可见性验证通过；当前 A3 分项计时待测 | 短分支新实测；长 Top-K 待复测 |
| Draft 正向 | FP4 压缩历史解包 / Reuse | 共享有序短前缀有 K4/K8/K16/K32 单卡对照 | 共享 bank 已采用；长历史整层和跨层复用收益待测 |
| Draft 正向 | 压缩历史 Attention / SWA 合并 | 共享 FP4 解包加稀疏合并，K4/K8/K16/K32、0–512 行调度配对 | K4 采用新调度；长上下文完整 Attention 子层待测 |
| Draft 正向 | Wo-A/Wo-B、逆 RoPE | A3 第 0 层 Wo 与 SWA 布局转换，K4/K8/K16/K32，留存开关配对 | 采用四头或八头分组；C1A/C2A 和跨 rank 完整层待测 |
| Draft 正向 | Attention TP 输出归并 | 有历史配对；当前 A3 分项计时待测 | 本轮未独立实测 |
| Draft 正向 | Attention mHC Post | 当前 A3 独立计时待测 | 本轮未独立实测 |
| Draft 正向 | FFN mHC Pre / Post | 前后两次独立计时，当前 A3 待测 | 本轮未独立实测 |
| Draft 正向 | MoE router | 记录路由分布、专家数与有效行；当前 A3 待测 | 本轮未独立实测 |
| Draft 正向 | MoE dispatch / EP 交换 | 记录有效包数、容量和字节；当前 A3 待测 | 本轮未独立实测 |
| Draft 正向 | MoE 共享专家 GEMM | 当前 A3 独立计时待测 | 本轮未独立实测 |
| Draft 正向 | MoE 路由专家 GEMM | 当前 A3 独立计时待测 | 本轮未独立实测 |
| Draft 正向 | MoE combine / FFN TP 归并 | 返回、合并与 TP 分开记；当前 A3 待测 | 本轮未独立实测 |
| Draft 正向 | LM head / Greedy / logits 回读 | Greedy、回读有配对；LM head 独立计时待测 | 本轮未独立实测 |
| Verify | 图内目标 Decode、输入准备、采样回读 | 主机准备覆盖容量 512/8192/16384；解包覆盖 1/2/4 owner 和 1/4/8/16 行 | 减少主机张量复制；目标整图待测 |
| Accept / rollback | SWA、C1A、C2A、拒绝后的回退或重放 | C2A 单层有 K4/K8 直接提交配对和状态校验 | SWA/C1A 及整图提交耗时待测 |
| Serving | 调度轮次、并发填空、D2H/H2D、可训练状态留存 | Draft/Verify staging、上传和回读有局部配对 | 固定长度矩阵已验证客户端；EP16 整轮调度与吞吐待测 |
| Online | 教师收集和传输 | 6 种收集方式配对，含有限性检查及重新上传 | 注册缓冲直写已采用；整模摊销待测 |
| Online | TV VJP、KL VJP | 有 1/7/15 行配对 | TV last-4 编译与注册；KL 本轮未独立复测 |
| Online | LM head VJP、TP 梯度分发与归并 | 有历史配对；当前 A3 分项待测 | last-4 EP16 编译/注册；本轮未独立实测 |
| Online | Final RMSNorm VJP、mHC collapse VJP | 当前 A3 单卡 K8/K16/K32、不同有效教师行数配对 | 反向融合已采用；EP16 热态时间待测 |
| Online | Attention post-mHC VJP | 有历史验证；当前 A3 分项待测 | last-4 EP16 编译/注册；本轮未独立实测 |
| Online | Wo-A/Wo-B 参数及输入 VJP | 当前 A3 L39 的 K16/K32、有效 1/7/满行均有配对；保持原版 | last-4 EP16 编译/注册；本轮未独立实测 |
| Online | 双向 Attention VJP | 有 K16/K32 dQ、dKV、dSink 配对；整层待测 | K16/K32 单卡实测；保留基线 |
| Online | QKV、RMSNorm、RoPE 参数及输入 VJP | 真实 L39 分片单卡，K16/K32 有效 1/7/满行 | 四头反向调度已采用；TP4 实卡通信待测 |
| Online | FFN mHC Pre/Post VJP、Router VJP | Post 有当前 A3 K16/K32、1/7/满行配对 | Post K16 并行调度已实测；Pre 与 Router 独立计时待测 |
| Online | 共享专家 VJP、路由专家 VJP | 共享专家 W8A8 有 10 组单卡配对；EP2 有真实专家反向验证 | 共享专家预缩放已采用；当前 EP16 器件耗时待测 |
| Online | INT8 scale/反量化、EP dispatch、返回和恢复 | 有历史配对；当前 A3 分开测计算、包数、字节和通信 | last-4 EP16 编译/注册；本轮未独立实测 |
| Online | 梯度统计与规约 | 有部分范数与有限性标志的单卡归约配对；通信仍按有效梯度、字节和组单独计时 | last-4 EP16 编译/注册；本轮未独立实测 |
| Online | Adam | 有历史配对；当前 A3 分 last-1/2/4 和冷/热态 | last-4 EP16 编译/注册；本轮未独立实测 |
| Online | D2D 权重发布 | 有历史配对；当前 A3 记录发布字节、rank 与版本切换耗时 | last-4 EP16 编译/注册；本轮未独立实测 |

## 3. 代表层对照

层号从 0 开始。代表层沿用同事重点关注的基模分支。Draft 对应层按自己的图记录是否刷新索引、是否读取已解包的 KV。线上反向另外按实际可训练后缀列层号。已有数字均标注各自子层边界。比较单层 Attention、MoE 子层或完整模型层时，把实际覆盖范围写进 Case，按相同范围填写中位数。

| 路径 / 层类型 | 层号 | 标准 Case | 当前局部样本 | 上次同边界 μs | 本次同边界 μs | 同口径 vLLM μs |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Decode / Draft SWA | 0 | B1，历史 8192，AR q1 或 Draft K8/K16 | 已有单卡 SWA 内核对照，anchor 0/19/128/257 | 待测 | 待测 | 待测 |
| C1A Full | 20 | 同上，记录 Top-K、逻辑与实际缓存行 | 短/长上下文分项计时待测 | 待测 | 待测 | 待测 |
| C1A Reindex | 24 | 同上，记录刷新 Top-K 和重读 KV 的边界 | 短/长上下文分项计时待测 | 待测 | 待测 | 待测 |
| C1A Reuse | 21 | 同上，区分复用和重读 | 当前 A3 完整层待测 | 待测 | 待测 | 待测 |
| C2A Full | 2 | 同上，记录 Top-K、提交行和压缩尾槽 | 单卡缓存提交 35.312→16.663 ms，含宿主提交 | 待测 | 待测 | 待测 |
| C2A Reuse | 3 | 同上，区分复用和重读 | 当前 A3 完整层待测 | 待测 | 待测 | 待测 |
| MoE 子层 | 3 | 同上，记录实际专家数 / token 和 EP 包数 | 当前 A3 整层与通信待测 | 待测 | 待测 | 待测 |
| Online Attention VJP | 39 | K16/K32，教师 1/7/满行，短/长历史 | 单卡 C1A 历史和共享 KV 反向有配对，范围见上表 | 待测 | 待测 | 待测 |
| Online 路由专家 VJP | 39 | 专家 0/247，1/7/16 行，稀疏/集中路由 | 单卡 17.745–19.231 ms，含局部重放与反向 | 待测 | 待测 | 待测 |

基模 Prefill 在同一组代表层另留一组记录（B1、8192 输入、chunk 8192、slab 2048），并注明属于基模参考。在线 last-2/4 逐层记录实际后缀，同时注明跨层、TP 和 EP 开销。当前表中老版本证据另见历史台账；任何新的对照都挂原始 trace、精度结果、版本及实际配置。
