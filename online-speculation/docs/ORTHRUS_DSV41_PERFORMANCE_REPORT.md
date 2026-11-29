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

### 日报填表

同一个日期内如有多次候选，分别用提交号或源码指纹标识。固定参考、上次和本次都写绝对值，同时写明单位和阶段。有上次同口径样本时计算「较上次」，有相同边界和形状的 vLLM 样本时填写参考列。原始报告随当日记录保留。

| 日期 / 提交 | Case / 阶段 | 算子或分组 | 统计范围 / 单位 | vLLM | 固定 PyPTO 基线 | 上次 PyPTO | 本次 PyPTO | 较上次 | 调用数 / 样本数 | 精度 / 证据 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |

### 逐项采集清单

每个分项有自己的计数和用例。列表中的「历史」均指早期 resident／1122，详细配置与样本见[优化台账](ORTHRUS_DSV41_OPTIMIZATION_LEDGER.md)。

| 路径 | 分项 | 当前 A3 计时覆盖 |
| --- | --- | --- |
| Draft 正向 | 输入 embedding / Engram / staging | 紧凑上传有配对；Engram lookup 和图内展开独立计时待测 |
| Draft 正向 | Attention mHC Pre | 当前 A3 独立计时待测 |
| Draft 正向 | Q-A/KV、Q-B 投影 | 有历史验证；当前 A3 独立计时待测 |
| Draft 正向 | Q/KV RMSNorm、RoPE | 有历史验证；当前 A3 独立计时待测 |
| Draft 正向 | MXFP8 滑窗解包和双向 SWA | 有 K8/K16/K32 配对；整图内分项待测 |
| Draft 正向 | C1A Indexer Top-K / Reindex | K8 历史可见性验证通过；当前 A3 分项计时待测 |
| Draft 正向 | C2A Indexer Top-K | K8 历史可见性验证通过；当前 A3 分项计时待测 |
| Draft 正向 | FP4 压缩历史解包 / Reuse | 当前 A3 三种解包方案有 K8/K16/K32 配对；层间复用有历史对照 |
| Draft 正向 | 压缩历史 Attention / SWA 合并 | 当前 A3 有 FP4 解包加稀疏合并配对；长上下文完整 Attention 子层待测 |
| Draft 正向 | Wo-A/Wo-B、逆 RoPE | 有历史验证；当前 A3 分项计时待测 |
| Draft 正向 | Attention TP 输出归并 | 有历史配对；当前 A3 分项计时待测 |
| Draft 正向 | Attention mHC Post | 当前 A3 独立计时待测 |
| Draft 正向 | FFN mHC Pre / Post | 前后两次独立计时，当前 A3 待测 |
| Draft 正向 | MoE router | 记录路由分布、专家数与有效行；当前 A3 待测 |
| Draft 正向 | MoE dispatch / EP 交换 | 记录有效包数、容量和字节；当前 A3 待测 |
| Draft 正向 | MoE 共享专家 GEMM | 当前 A3 独立计时待测 |
| Draft 正向 | MoE 路由专家 GEMM | 当前 A3 独立计时待测 |
| Draft 正向 | MoE combine / FFN TP 归并 | 返回、合并与 TP 分开记；当前 A3 待测 |
| Draft 正向 | LM head / Greedy / logits 回读 | Greedy、回读有配对；LM head 独立计时待测 |
| Verify | 图内目标 Decode、输入准备、采样回读 | 回读有配对；按 Verify 宽度及活跃行分项测前向 |
| Accept / rollback | SWA、C1A、C2A、拒绝后的回退或重放 | C2A 有单层配对；其它分项有历史对照，当前 A3 待测 |
| Serving | 调度轮次、并发填空、D2H/H2D、可训练状态留存 | 有调度原型与单项传输对照；当前 A3 整轮待测 |
| Online | 教师收集和传输 | 教师回读有配对；有效行、分次次数和完整反馈队列独立记录 |
| Online | TV VJP、KL VJP | 有 1/7/15 行配对 |
| Online | LM head VJP、TP 梯度分发与归并 | 有历史配对；当前 A3 分项待测 |
| Online | Final RMSNorm VJP、mHC collapse VJP | 有历史验证；当前 A3 分项待测 |
| Online | Attention post-mHC VJP | 有历史验证；当前 A3 分项待测 |
| Online | Wo-A/Wo-B 参数及输入 VJP | 当前 A3 L39 的 K16/K32、有效 1/7/满行均有配对；保持原版 |
| Online | 双向 Attention VJP | 有 K16/K32 dQ、dKV、dSink 配对；整层待测 |
| Online | QKV、RMSNorm、RoPE 参数及输入 VJP | 有历史验证；当前 A3 分项待测 |
| Online | FFN mHC Pre/Post VJP、Router VJP | 有历史验证；当前 A3 分项待测 |
| Online | 共享专家 VJP、路由专家 VJP | 路由专家有 1/7/16 行配对；共享专家当前 A3 待测 |
| Online | INT8 scale/反量化、EP dispatch、返回和恢复 | 有历史配对；当前 A3 分开测计算、包数、字节和通信 |
| Online | 梯度统计与规约 | 有部分范数与有限性标志的单卡归约配对；通信仍按有效梯度、字节和组单独计时 |
| Online | Adam | 有历史配对；当前 A3 分 last-1/2/4 和冷/热态 |
| Online | D2D 权重发布 | 有历史配对；当前 A3 记录发布字节、rank 与版本切换耗时 |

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
