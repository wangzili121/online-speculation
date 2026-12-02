# Orthrus draft 权重梯度调度

仅将 16 行 GDN QKV 和 Full Attention Q 权重梯度的每任务分组从 16 改为 32。数学计算、精度、参数范围和显式调度覆盖不变，其他形状仍使用原默认值。last-4 实际改变三个 GDN QKV dW 和一个 Attention Q dW。

## 固定条件及结果

111 的一张 910B3；真实 Qwen3.8-27B 冻结权重及 step160 head，合成的非零隐状态、历史和教师输入；物理 16 行、context 512、TV loss。采用同输入交错测量，每组预热两次、计时八次。完整图计时包含同步 host dispatch 和设备执行，不包含模型加载、编译、输入上传和精度读回。关闭 profiler 和运行时 TIMING 日志。

| 运算 / 输入 | 原调度 ms | 新调度 ms | 精度 |
| --- | ---: | ---: | --- |
| 单独 GDN QKV dW：16×10240 与 16×5120 | 1.747 | 1.522 | 逐位一致 |
| 单独 Attention Q dW：16×12288 与 16×5120 | 1.839 | 1.637 | 逐位一致 |
| last-4：history 0、K8、监督 3 行 | 72.434 | 72.337 | logits、loss、33 个梯度逐位一致 |
| last-4：history 127、K8、监督 7 行 | 73.215 | 72.791 | logits、loss、33 个梯度逐位一致 |
| last-4：history 496、K16、监督 15 行 | 74.522 | 74.308 | logits、loss、33 个梯度逐位一致 |

独立算子调用的耗时降低约 11%–13%；完整前反向仅约 0.1%–0.6%，不足以宣称端到端服务有显著提速。16 项 CPU 回归覆盖实际 last-4 图、显式覆盖和未调优形状。单算子旧数据与完整图新数据是各自独立的同条件比较，不能直接相加。

证据：[完整图样本及全部梯度差异](validation/pypto-qwen38/tp2-round6-20261201/training-schedules-clean.json)、[单算子原始样本](validation/pypto-qwen38/tp2-round6-20261201/vjp-matrix.json)、[环境](validation/pypto-qwen38/tp2-round6-20261201/clean-environment.json)。

## TP2 在线服务复验

Qwen3.8-27B serving `3813f0e` 搭配学习器 `b15ecf4`，同一对 910B3、BF16、step160 四层后缀 head、512 总上下文、物理 16 行训练、逻辑 K8 和三候选。7 个请求各生成 32 个 token，覆盖 64/256-token 输入、单请求和双请求，并含 temperature=1、Top-K 8。在线每 4 个验证轮次更新一次，全部 20 步均发布。Greedy 输出匹配同 worker AR，六个 rank-0 发布分片逐字节匹配打包结果。

AR、固定 head 和持续更新分别为 19.65、27.27、18.11 tok/s，均计入请求调度与预填充，在线组另计入反馈、训练与发布。这里使用高频更新验证连续发布，单算子收益以上述独立对照为准。全层 head 与 last-4 同时加载超出该双卡显存预算，后缀 head 通过启动和运行验收。

## 全层 head 与原生 TP2 对照

基模仓 `a2-orthrus-tp2` 的 `8fa7c51` 固定此处已验证的学习器提交 `b15ecf4`。推理代码 `3813f0e` 另在同两张 A2 上测试真实 BF16 27B，12 道 GSM8K、每道生成 64 token、512 总上下文、greedy，关闭 prefix cache 与异步调度。Orthrus 用已训练的全层 head，和 MTP3 均最多三候选。

| 方法 | 单请求 tok/s | 双请求合计 tok/s |
| --- | ---: | ---: |
| AR | 22.15 | 41.83 |
| 原生 MTP3 | 65.88 | 108.97 |
| Orthrus K4 | 31.45 | 57.30 |
| Orthrus K8 | 30.94 | 56.57 |

两种并发下，全部 MTP3、Orthrus 序列逐 token 匹配 AR。K4 是本轮更快的 Orthrus 配置，较 AR 快 42.0% / 37.0%。同为 K4 时，Orthrus 接受 499 / 499 个候选，MTP3 接受 532 / 531 个候选。Orthrus K4 单/双请求累计起草 11.18 / 5.89 s，验证 12.63 / 7.12 s。MTP3 单/双请求的融合调用合计 11.28 / 6.71 s。这一组固定 head 的吞吐与上一节持续更新测试各自独立。

## TP2 推理优化复验

基模仓 `a2-orthrus-tp2` 的 `c619e3d` 包含两项通过真实 BF16 27B 双卡验证的改动。测试固定全层 head、512 上下文、三候选，单请求和双请求分别在同一对卡上交错测量两组。每项独立对照，收益不可直接相加。

| 改动与逻辑块 | 单请求 tok/s | 双请求合计 tok/s | 数值结果 |
| --- | ---: | ---: | --- |
| K4 起草归约只交换有效行 | 32.17 → 32.59 | 58.37 → 58.77 | 含跨页与尾部的 10 次真实起草全词表 logits 相同，生成输出和接受、拒绝统计相同 |
| K8 复用原生验证输入打包 | 31.98 → 32.09 | 58.05 → 58.23 | token、接受、拒绝和验证轮数相同，CPU 打包缓冲含 BF16 RoPE 逐位一致 |

起草归约仅在固定 head 且物理容量大于逻辑块宽时启用。归约协议另对九组实际行宽和混宽输入验证了逐位输出及通信信号复用。双请求的首行采样批量读回通过种子和结果回归，端到端收益不稳定，继续使用按行读取。

## 单反馈块反向和 rank-0 发布

last-4 每次只训练一个反馈块时，反向结果直接写入已清零的 Adam 累加缓冲。多个反馈块仍逐块累加。单卡隔离实测覆盖物理 16 行、逻辑 K8/K16、历史 0/127/256/496 和 3/7/15 个监督位置。五次正常更新及一次非有限梯度拒绝中，logits、loss、FP32 参数、两个 Adam 动量和渲染结果均逐位一致。完整单步中位数为 117.10 → 109.10 ms。

同两张 A2、真实 27B BF16、step160 last-4、K8 三候选、512 上下文进行服务对照。每 4 轮更新一次，每步发布，覆盖 64/256-token 输入、一个或两个并发请求、greedy 与 temperature=1/Top-K 8。rank 0 的三个 3072×5120 BF16 Z 切片直接写入本卡待发布 bank，rank 1 保持原发布路径。两组各完成 20 次更新与发布，greedy 输出与 AR 相同，同种子采样、接受与拒绝计数和最后一次更新统计相同。七个 rank-0 分片的核对逐字节通过。

| 指标 | 修改前 | 修改后 |
| --- | ---: | ---: |
| 完整在线流吞吐（tok/s） | 14.72 | 19.03 |
| 单步更新，含发布排布及读回（ms） | 238.52 | 155.64 |
| 单步发布，含排布、读回及上传（ms） | 233.20 | 78.18 |

更新和发布两行的计时有重叠。旧版发布耗时较此前双卡基线偏高，这一组整流结果包含同机负载波动。用于确认算子本身收益的独立对照中，90 MiB 的 rank-0 卡内切片发布耗时为 32.64 → 0.90 ms。高频更新的服务测试仍低于同进程的固定 head 吞吐 28.59 tok/s。

## 短块 verifier 宽投影

基模仓 `de3a335` 在 Orthrus 单步最多四个验证位置、物理 M16 时使用现有宽投影及 M16 FFN 调度，沿用原 GDN 状态快照和回滚。4/6 卡的同进程性能对照使用真实 BF16 27B、全层 head、512 上下文、K8 三候选，12 道相同请求各生成 64 token。

| 并发 | 原版 tok/s | 宽投影 tok/s | 原版验证累计 s | 宽投影验证累计 s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 31.33 | 31.95 | 12.60 | 12.11 |
| 2 | 56.42 | 57.96 | 7.15 | 6.87 |

四组输出逐 token 匹配 AR，接受及拒绝统计一致。独立双卡探针覆盖历史位置 31 至 506、跨页、不同输入宽度的单／双请求及保留前缀长度 1、2、3。33 行完整 BF16 logits、9 组恢复或提交后的卷积、递推和 KV 状态，以及 9 行续写 logits 均逐位一致。

## 同进程块宽扫描

在同一对 A2 上，用相同的 12 道 GSM8K、每条 64 个输出 token、512 上下文和 greedy 配置，对比原生 AR、MTP3 和固定全层 head 的 Orthrus。Orthrus 使用每次最多四行的 verifier。四种宽度覆盖单／双请求，全部 96 个 Orthrus 序列与原生 AR 逐 token 一致，MTP3 的两档也一致。

| 方法 | 块宽 K | 候选上限 | 单请求 tok/s | 双请求合计 tok/s |
| --- | ---: | ---: | ---: | ---: |
| AR | — | 0 | 21.51 | 40.03 |
| 原生 MTP3 | — | 3 | 64.93 | 107.63 |
| Orthrus | 4 | 3 | 31.59 | 57.73 |
| Orthrus | 6 | 5 | 30.99 | 51.43 |
| Orthrus | 8 | 5 | 31.19 | 52.01 |
| Orthrus | 8 | 7 | 30.58 | 51.80 |

K4 三候选在本轮两种并发下最快，比 AR 高 46.81%／44.21%，吞吐分别达到同候选数 MTP3 的 48.65%／53.64%。K8 七候选在单／双请求每轮平均接受 2.28 个，K4 约为 1.97／2.00 个。当前每次最多验四行，更长的已接受前缀会触发额外整网验证。各宽度共用同一进程中的常驻 head，两个原生基线分别在同卡运行。[形状、逐档吞吐和阶段用时](validation/pypto-qwen38/tp2-round6-20261201/matched-width-baselines.json)

## 高接受数与跨页八行验证

另一对 A2 上固定实际 27B、K8 七候选、512 上下文、12 条相同 GSM8K 题及每条 64 个输出。两组都执行真实 draft、四行 verifier 与回滚。受控组交替注入 4 或 5 个参考 AR 候选，接受数包含尾部裁剪。所有生成序列逐 token 与参考 AR 一致。

| 并发 | 原始／受控平均接受数 | 原始／受控 tok/s | 原始／受控整网验证次数 |
| ---: | ---: | ---: | ---: |
| 1 | 2.28／4.25 | 31.51／37.96 | 276／276 |
| 2 | 2.28／4.22 | 52.03／69.28 | 161／138 |

这组量化了已有服务在高接受数下的吞吐。八行候选把每条请求分成至多两组四行，一次调用主模型，Attention 继续按逐 token 路径的跨页归约顺序计算。七组真实 27B 单／双请求中，71 行完整 BF16 验证 logits、10 行续写 logits 和 10 组 KV、GDN 卷积及递推状态全部逐位匹配 AR。[受控回放数据](validation/pypto-qwen38/tp2-round6-20261201/target-acceptance-replay.json) · [整网精度汇总](validation/pypto-qwen38/tp2-round6-20261201/grouped-eight-parity.json)

原生基线所用的同一对 A2 上，使用相同的模型、GSM8K 请求、512 总上下文和 greedy 配置。K8 七候选的两种 verifier 在同进程对照，全部生成序列逐 token 匹配 AR。原生 MTP3 使用三候选。

| 并发 | 平均接受数 | 四行 tok/s | 八行 tok/s | 原生 MTP3 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.28（实际 head） | 31.46 | 34.32 | 64.93 |
| 2 | 2.28（实际 head） | 52.56 | 58.90 | 107.63 |
| 1 | 4.48（受控回放） | 39.77 | 55.44 | 64.93 |
| 2 | 4.45（受控回放） | 70.37 | 95.27 | 107.63 |

受控条件下，八行的整网验证次数从单／双请求的 264／138 降至 138／72。相对 MTP3 的吞吐差距为 14.61%／11.48%。受控回放保留计算和提交开销，使用预先算出的 AR 候选来覆盖指定的接受区间。[同卡吞吐、形状和阶段时间](validation/pypto-qwen38/tp2-round6-20261201/grouped-eight-serving.json)

部署提交 `be12534` 在 `a2-orthrus-tp2` 增加 `--orthrus-verify-rows 8`。适用范围为固定 head、512 上下文、4–7 个候选和纯 greedy 请求批。合并版在 111 原生基线同卡复验 96 个生成序列，全部逐 token 匹配 AR。带一个或两个采样请求的批均沿四行路径，temperature=1、Top-K8 的固定种子输出一致。所测 K8 组中，单请求的七候选最快（34.51 tok/s），双请求的五候选最快（59.74 tok/s）。16 项 CPU 回归通过，另一对 A2 上完整 logits、KV 和 GDN 状态逐位一致。[部署复验原始指标](validation/pypto-qwen38/tp2-round6-20261201/grouped-eight-release.json)

同一部署代码的原生路径在 111 卡 5/7 补测。使用相同模型索引和 12 条 GSM8K 请求，各生成 64 个 token。AR 为 22.09／41.66 tok/s，MTP3 为 65.92／108.93 tok/s。单／双请求的 token 输出与早期参考逐位一致，MTP3 候选、接受与拒绝计数一致。部署版固定 head 的两个最佳配置较 AR 快 56.2%／43.4%。[同卡发布回归](validation/pypto-qwen38/tp2-round6-20261201/native-release-regression.json)

八行 verifier 的逐行 TP 归约在两张 A2 上使用 16×5120 物理布局、连续 128 次通信。7／12／16 行有效输入的耗时分别从 6.73／6.86／6.76 ms 降到 3.24／4.25／4.55 ms，两 rank 的残差及 RMSNorm 结果逐位一致。真实 27B 整网以未开启宽投影的版本为基线，现有 head 的单／双请求为 34.39／58.43 → 34.88／60.47 tok/s，约 4.5 的受控回放为 54.08／92.80 → 57.20／97.18 tok/s。同进程四组的输出和验证统计一致，七种跨页与回滚布局的全词表 logits、后续输出和 KV、GDN 状态逐位一致。与部署版宽投影的组合另行复验。[归约实测](validation/pypto-qwen38/tp2-round6-20261201/verifier-rowwise-reduce.json) · [整网实测](validation/pypto-qwen38/tp2-round6-20261201/grouped-rowwise-serving.json)

部署提交 `be45225` 为八行 verifier 复用原生 M16 投影。61 卡 0/1 同进程、真实 27B BF16、K8 七候选，实际 head 的单／双请求分别由 34.01／59.00 提到 34.75／60.09 tok/s。平均接受约 4.5 的受控回放由 55.35／94.51 提到 56.28／97.65 tok/s。验证累计耗时下降 2.91%–4.86%，所有 greedy 输出、接受和拒绝计数一致。71 行全词表 logits、10 行续写和 10 组 KV 与 GDN 状态逐位一致。[八行宽投影指标](validation/pypto-qwen38/tp2-round6-20261201/grouped-wide-projection.json)

起草 GDN 将每个块的 Q/K/V 一次搬入向量缓冲。同一次 dispatch 计算 48 层，单／双请求四种有效块宽逐位一致且未改写历史。隔离用时减少约 7–56 μs，尚未达到启用整网候选的收益量级。[GDN 实测](validation/pypto-qwen38/tp2-round6-20261201/draft-gdn-resident.json)

两项隔离测试沿用部署实现。其一将 48 层的 GDN Q/Z 投影合为一次提交。M16、四组旋转 BF16 权重时，原版、原生 Fixpipe 和按 512 列累加的均衡融合分别为 3.230、3.474、3.169 ms，结果均逐位一致。其二在最多八行的验证块只保存奇数位置的 GDN 快照，需要时按原计算顺序补一步。双请求满块的快照数据量从 1008 MiB 降到 576 MiB，七组状态和输出逐位一致，验证与恢复总耗时变化小于 0.035 ms。[Q/Z 原始数据](validation/pypto-qwen38/tp2-round6-20261201/draft-qz-projection.json) · [GDN 回滚原始数据](validation/pypto-qwen38/tp2-round6-20261201/gdn-sparse-rollback.json)

起草侧 LM 投影与 greedy top-1 融合的六组 M16 独立对照逐位一致，从 2.05–2.22 ms 降到 1.81–1.86 ms。整网 K4 三候选的单请求为 32.88 → 32.88 tok/s，双请求为 59.64 → 59.81 tok/s。全部 greedy 以及纯采样、混合温度的固定种子输出一致。该版本仍为独立候选。[起草服务指标](validation/pypto-qwen38/tp2-round6-20261201/draft-top1-serving.json)

## last-4 权重发布微基准

双卡间传输各三个 BF16 层片，更新写到 rank 1 的待发布缓冲。QKV 为 150 MiB（每层 5120×5120），输出投影为 90 MiB（每层 5120×3072）。同卡交错八次，从两批不同输入核对全部 BF16 位。向目标卡直接推送分别为 10.15、7.00 ms，主机中转为 76.40、46.63 ms。服务候选按层复用通信窗口，完整在线发布与启动成本另行复验。[原始采样](validation/pypto-qwen38/tp2-round6-20261201/peer-matrices-copy.json)

同进程复验使用真实 27B、512 上下文、step160 四层后缀 head、K8 三候选、更新间隔四轮并每步发布。160 个生成 token 覆盖单／双请求、greedy 和 temperature=1 Top-K8。各组 20 次更新的输出、接受／拒绝计数和非耗时训练统计一致。

| 已预热的路径 | 吞吐 tok/s | 平均发布 ms |
| --- | ---: | ---: |
| rank 0 Z 本地发布 | 16.92 | 145.21 |
| 再加 GDN 状态直读 | 16.85 | 139.66 |
| 再加 rank 1 Z 跨卡发布 | 17.22 | 124.81 |

状态直读首次调用 3.16 s，跨卡 Z 首次调用 3.13 s。表中独立列出预热后的服务吞吐，启动成本保存在原始统计。固定 head 对照为 28.59 tok/s。[分阶段数据](validation/pypto-qwen38/tp2-round6-20261201/prewarmed-publication.json)

在同一对卡、同一进程加入 QKV 和输出投影直传后，三个方案重新从相同 step160 head 与 Adam 初始状态各运行 20 次更新。各方案生成 token、接受／拒绝计数、非耗时更新统计，以及两 rank 的 QKV、Z 与输出投影六组完整 bank 哈希一致。

| 已预热的路径 | 吞吐 tok/s | 平均发布 ms |
| --- | ---: | ---: |
| rank 0 Z 本地发布 | 18.01 | 100.90 |
| 再加 GDN 状态直读和 rank 1 Z 跨卡发布 | 18.65 | 86.91 |
| 再加 rank 1 QKV 和输出投影跨卡发布 | 19.66 | 58.55 |

同进程的 AR 为 20.02 tok/s，固定 head 为 27.93 tok/s。四个通信域各自第一次使用约 3.1 s，合计约 12.5 s，计在初始化栏。样本包含 160 个输出 token、单／双请求、greedy 与 temperature=1；不采用该短流评估长周期学习增益。[跨卡服务数据](validation/pypto-qwen38/tp2-round6-20261201/peer-matrices-online.json)

更换为一个共享通信窗口后，独立双卡发布两批各 330 MiB，目标 BF16 bank 逐字节一致。通信窗口由 170 MiB 降到 50 MiB，首次整组发布由 10.09 s 降到 3.14 s，十次交错测量的稳定中位数为 22.34 → 23.80 ms。真实 TP2 last-4 的三个方案各完成 20 次更新和发布，六组 bank 哈希一致。独立窗口和共享窗口的预热后吞吐分别为 20.61、20.55 tok/s，平均发布为 47.87、49.59 ms；rank 0 本地发布为 19.88 tok/s、64.15 ms。共享模式主要降低冷启动和内存占用，整网仍采用隔离验证。[双卡传输与服务结果](validation/pypto-qwen38/tp2-round6-20261201/shared-publication-window.json)

把 Z 和输出投影的三个窄层片各合并到一次提交后，双卡稳定态发布从独立窗口的 22.55 ms 降到 21.06 ms，低于逐层共享窗口的 24.11 ms。分组共享窗口占 90 MiB，第一次整组发布 3.14 s，330 MiB 的两批传输均逐位一致，真实服务复验仍在执行。[分组传输数据](validation/pypto-qwen38/tp2-round6-20261201/grouped-publication-transfer.json)

## K16 和 K32 八行分组验证

111 卡 5/7 使用同一 BF16 27B、512 上下文和 12 个 GSM8K 请求，每条生成 64 token。K16 和 K32 分别起草最多 15 和 31 候选，长接受前缀用多次八行验证处理。四行、八行与两档并发的实测生成序列都逐 token 匹配 AR。temperature=1 和混合批在两种设置下同种子一致，验证继续用四行。

| 物理块宽与八行验证配置 | 每轮接受数（单／双） | 单／双请求 tok/s |
| --- | ---: | ---: |
| K16 现有全层 head | 2.30／2.31 | 33.55／56.38 |
| K32 现有全层 head | 2.28／2.30 | 31.50／50.93 |
| K16 约 4.5 接受数回放 | 4.48／4.45 | 54.23／90.36 |
| K32 约 4.5 接受数回放 | 4.48／4.45 | 51.01／82.13 |
| K16 长接受前缀回放 | 11.53／11.47 | 80.13／131.97 |
| K32 长接受前缀回放 | 22.50／22.44 | 97.37／142.34 |

同卡原生 MTP3 为 65.92／108.93 tok/s。长前缀回放通过参考 AR 注入目标接受长度，保留真实起草、验证与回滚开销。现有 head 的实测仍以 K8 表现最好，单请求七候选、双请求五候选。K16 和 K32 对照使用八行部署版本 `be12534`。[同卡块宽和接受数](validation/pypto-qwen38/tp2-round6-20261201/matched-long-widths.json)

A2 TP2 发布提交 `1b4386c` 组合了 M16 投影与八行分组验证的候选上限。真实 27B、512 上下文、K32/31 候选、三条 GSM8K 各 64 token。单／双请求的受控长前缀均接受 180 个候选、各 8 个请求轮次，分别发出 26／20 次验证调用。单／双全部输出匹配同卡 AR，temperature=1 和混合批同种子与四行回退一致。17 项 CPU 测试通过。[发布回归](validation/pypto-qwen38/tp2-round6-20261201/grouped-long-release-smoke.json)

K8 七候选在同卡的约 4.5 受控回放中达到单／双请求 55.44／95.27 tok/s，MTP3 为 64.93／107.63 tok/s。回放保留起草开销，接受数按每个有起草的请求轮计，排除主模型补出的 token。新离线 head 尚待在同一评测设置下对比。[K8 吞吐与接受数](validation/pypto-qwen38/tp2-round6-20261201/k8-matched-acceptance.json)

## 90 MiB 分组发布的服务回归

真实 TP2 last-4 同进程测试覆盖单／双请求、greedy 和 temperature=1 Top-K8、K8 三候选、512 上下文。三组各 20 次更新与发布，全部输出、非耗时训练统计、两 rank 六组活跃 BF16 bank 哈希一致。rank 0 本地发布、独立跨卡窗口、90 MiB 分组窗口单次平均发布 149.31／94.85／93.57 ms，服务吞吐 16.50／18.29／18.36 tok/s。分组窗口主要节省首次发布初始化。[服务数据](validation/pypto-qwen38/tp2-round6-20261201/grouped-publication-online.json)

## 八行宽投影和逐行 TP 归约组合

61 卡 0/1，真实 Qwen3.8-27B BF16、TP2、K8 七候选，512 上下文，12 条留出 GSM8K 各生成 64 token。保持 M16 宽投影，仅变更八行 verifier TP 归约并融合 Attention 残差与 RMSNorm。七种跨页、拒绝及批布局中，71 行全词表 BF16 logits、10 行续写和 10 组保留 KV/GDN 状态均逐位匹配 AR。A/B 的生成序列、接受与拒绝计数及验证次数相同。

| 负载 | 宽投影 tok/s | 加逐行归约 tok/s | 吞吐变化 | 验证耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| 单请求，实际 head | 34.44 | 35.78 | +3.90% | −5.85% |
| 双请求，实际 head | 58.82 | 61.90 | +5.24% | −5.85% |
| 单请求，约 4.5 受控回放 | 56.10 | 57.95 | +3.28% | −5.39% |
| 双请求，约 4.5 受控回放 | 96.10 | 99.05 | +3.07% | −4.03% |

[同进程吞吐](validation/pypto-qwen38/tp2-round6-20261201/wide-projection-rowwise-serving.json) · [逐位精度](validation/pypto-qwen38/tp2-round6-20261201/wide-projection-rowwise-parity.json)

相同八行验证布局上，GDN 递推和 RMS 门控的融合候选也通过七组整网精度检查。吞吐仍需同进程对照。[GDN 融合精度](validation/pypto-qwen38/tp2-round6-20261201/wide-gdn-gate-parity.json)

## 分组发布的生产配置复验

61 卡 4/6，TP2 真实 27B BF16，512 上下文、K8 三候选、最后四层每 4 轮更新并每步发布。生产启动选项的两组各 20 次更新与发布，输出、非耗时更新记录和两 rank 六组 BF16 bank 逐位一致。第一个配置通过主机发布 rank 1；跨卡分组发布使平均发布时间从 151.25 降到 63.05 ms，平均反馈时间从 13.56 降到 9.77 ms，预热后吞吐从 16.86 提至 19.83 tok/s。冻结 head 与 AR 为 27.43 和 19.49 tok/s。首次 GDN 状态读取及分组发布各约 3.12 s，单独记入预热。生产默认保持原发布路径，按卡型和请求流选择开启。[生产入口实测](validation/pypto-qwen38/tp2-round6-20261201/grouped-publication-release.json)

## 起草 TP 归约与 RMSNorm 融合台架

111 卡 4/5，输入 16×5120，128 个互相依赖的通信 epoch。七种单／双请求有效行布局的 BF16 输出逐位一致，填充输出和信用信号全部归零。配对的六／八个有效行及满 16 行覆盖中，融合每 128 个 epoch 节省 1.27–1.33 ms。台架计时包含一次 host dispatch，整网对照和真实 draft logits 校验单独执行。[形状、精度和全部计时](validation/pypto-qwen38/tp2-round6-20261201/draft-reduction-rms.json)

逐行归约已合入 fork `e0e0a7f`。部署版 K32/31 候选在真实 BF16 27B、512 上下文、三条 GSM8K 上通过单／双请求验证。长前缀回放均为 8 个请求轮、180 个接受 token，分别执行 26／20 次验证，输出和旧版计数一致。temperature=1 和混合批仍走四行，固定种子输出匹配旧版。K32 回放用于验证功能，可用完整同卡吞吐对照另外复验性能。[发布回归](validation/pypto-qwen38/tp2-round6-20261201/rowwise-k32-production.json)

八行 GDN 递推与 RMS 门控融合候选在 61 卡 2/7 做同进程 A/B。真实 BF16 27B、K8 七候选、512 上下文、12 条 GSM8K 各生成 64 token，全部输出和接受／拒绝计数一致。旧 head 单／双请求收益 +0.55%／−0.31%，约 4.5 回放为 +2.45%／−0.68%。当前部署保留已验证的逐行归约方案。[GDN 实测](validation/pypto-qwen38/tp2-round6-20261201/wide-gdn-gate-serving.json)

## 最后一层 Attention Q/O 权重传输

111 卡 4/5，BF16 rank 1 的 Q/O 分片分别为 6144×5120 和 5120×3072，共 90 MiB。两批权重、10 次预热后交错采样。独立测试把目标先填 NaN，再核对两份 BF16 分片逐位一致。主机往返中位数 21.81 ms，一次跨卡传输为 5.87 ms，降低 73.1%。独立通信窗口首次运行 3.80 s，服务候选使用 last-4 原有 90 MiB 窗口，整网复验另行记录。[传输原始数据](validation/pypto-qwen38/tp2-round6-20261201/full-attention-qo-transfer.json)

## 随机采样的主机开销

CPU 台架使用 248,320 词表、temperature=1、Top-K8 和相同种子，逐轮核对 token 与 RNG。预测下一组四个候选后再合并验证，对满四个接受的 K8 测例可把验证调用从 2 降到 1，主机耗时约 71.73→72.06 ms。首组拒绝时验证调用仍为 1，而多预测一组使主机约多用 34.68–35.08 ms。K32 满接受压力的 CPU 计时波动较大。部署保留现有随机采样分组，先降低现有路径每行的开销。[采样前瞻台架](validation/pypto-qwen38/tp2-round6-20261201/sampled-lookahead-cpu.json)

延迟到拒绝或补发时才计算整条目标概率归一化，接受判断只归一化被验证的一个分量。真实词表的 CPU 台架在四行、Top-K8、Top-K64 和稠密分布上，同种子输出和最终 RNG 逐位一致。Top-K8 四行全收中位数从 0.936 降到 0.508 ms，第三个候选后拒绝为 5.170→4.932 ms。整网对照继续使用原来的四行随机验证和相同的草稿 head。[采样归一化台架](validation/pypto-qwen38/tp2-round6-20261201/sampled-lazy-normalize-cpu.json)

真实 last-4 A/B 在 61 卡 2/7 完成。BF16 Qwen3.8-27B、512 上下文、K8 三候选、每 4 轮更新且每步发布，覆盖单双请求和 temperature=0/1。两组各 20 次更新和发布，逐 token、非耗时训练统计及两 rank 十组 BF16 bank 哈希一致。原分组发布和 Q/O 扩展的预热吞吐为 19.84／20.40 tok/s，平均发布时间为 58.26／44.33 ms。rank 1 Q/O 使用现有 90 MiB 窗口。AR 和冻结 head 为 20.63／28.85 tok/s，首次通信约 6.13 s，计入预热。保持分组发布为可选功能。[整网原始数据](validation/pypto-qwen38/tp2-round6-20261201/full-attention-qo-serving.json)

## 发布版原生基线与 K8

111 卡 5/7、TP2、同一 BF16 27B、512 上下文、12 条 GSM8K 各 64 token，greedy。发布版本 `e0e0a7f` 的全部 AR、MTP3 与 K8 阶段输出逐 token 一致。K8 五候选受控接受数为每个有起草的请求轮 4.478／4.449，不含主模型补发 token。

| 路径 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: |
| AR | 22.19 | 42.11 |
| 原生 MTP3 | 66.89 | 109.20 |
| K4 / 三候选，独立编译 | 32.96 | 59.53 |
| K4 / 三候选，通过 K8 已编译图 | 32.92 | 59.61 |
| K8 / 五候选，旧 head | 36.37 | 62.37 |
| K8 / 七候选，旧 head | 36.20 | 62.42 |
| K8 / 五候选，约 4.5 接受数回放 | 59.54 | 101.56 |
| K8 / 七候选，约 4.5 接受数回放 | 58.26 | 100.66 |

K8 五候选的受控回放与 MTP3 相差约 11.0%／7.0%。相同候选预算的独立 K4 三候选比 MTP3 慢 50.73%／45.49%。[K4](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-standalone-k4.json)[AR](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-mtp3.json) · [K8](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-orth8.json)

K16/15 和 K32/31 在同一对卡、相同 checkpoint、512 上下文及 12 条留出请求上通过逐 token 精度复验。旧 head 单／双请求的 K16 为 35.46／59.51 tok/s（平均接受 2.30／2.31），K32 为 32.75／52.86 tok/s。约 4.5 受控回放的 K16/K32 分别达到 56.97／95.73 和 52.98／85.15 tok/s。在已测宽度中，旧 head 单请求最佳为 K8 五候选 36.37 tok/s，双请求最佳为 K8 七候选 62.42 tok/s，五候选双请求为 62.37 tok/s。[完整宽度指标](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-standalone-summary.json) · [K16](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-orth16.json) · [K32](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-orth32.json)

## K8 高接受数回放

111 卡 5/7、TP2、同一 BF16 27B、512 上下文、12 条留出 GSM8K、greedy、每条 64 token。以 AR 的 token 控制接受前缀，保留真实起草、主模型验证及回滚。全部结果逐 token 匹配 AR，表中的实际平均接受数排除补发 token。

| 候选数 / 计划接受数 | 实际平均接受数，单／双请求 | 吞吐 tok/s，单／双请求 | 相对原生 MTP3，单／双请求 |
| --- | ---: | ---: | ---: |
| 5 / 5 | 4.727／4.697 | 59.91／109.83 | −10.42%／+0.57% |
| 7 / 5 | 4.727／4.697 | 60.37／107.34 | −9.74%／−1.71% |
| 7 / 6 | 6.000／5.963 | 72.59／127.79 | +8.52%／+17.02% |
| 7 / 7 | 6.875／6.833 | 81.89／141.92 | +22.43%／+29.96% |

约 4.7 个时，双请求与 MTP3 基本持平，单请求仍低约一成。在已测点中约 6 个时两种并发均明显超过 MTP3。结果用于评估当前 serving 的容量，真实 head 的吞吐取决于各请求的接受长度和拒绝位置。[回放数据](validation/pypto-qwen38/tp2-round6-20261201/rowwise-high-acceptance-replay.json) · [逐组指标](validation/pypto-qwen38/tp2-round6-20261201/rowwise-high-acceptance-summary.json)

## 混合请求验证

61 卡 4/6、K32/31 候选、12 条 GSM8K、512 上下文。逐请求的输出、采样 RNG 以及候选和接受计数一致。真实混合批的验证调用由 159 降到 141，强制 greedy 长前缀的两种行顺序分别由 185→138 和 182→137。两个采样请求保持各四行和 155 次验证，同样路径仍有 12.5% 墙钟波动。保留此轮精度与调用数，关闭运行时跟踪后二次交错测量，作为部署决策依据。[K32 混合批原始数据](validation/pypto-qwen38/tp2-round6-20261201/k32-mixed-verification.json)

61 卡 0/1 关闭跟踪后，对 K8 七候选、512 上下文和八条 GSM8K（各 64 token）交错复测。真实混合批的验证调用由 112 降至 100，吞吐从 30.80 升至 31.56 tok/s。受控长前缀回放由 124 降至 92 次验证，吞吐从 28.83 升至 33.56 tok/s。纯采样保持 108 次验证，吞吐为 22.68／22.46 tok/s。三种用例的输出、接受统计和最终 RNG 一致。[K8 交错对照](validation/pypto-qwen38/tp2-round6-20261201/k8-mixed-verification-abba.json)

## 本轮整网取舍

起草 TP 归约只融合 Attention 后 RMSNorm 的同进程复验在 61 卡 4/6 完成，512 上下文、K8 七候选，12 条 GSM8K 各 64 token。单／双请求共 42 行 BF16 全词表 draft logits 的哈希一致，全部输出及接受数相同。实际旧 head 单／双请求吞吐变化 +1.49%／−0.17%，约 4.5 受控回放是 +2.65%／+0.37%。起草耗时降低 1.70%–4.20%，同时融合下一层输入 RMSNorm 的版本在单请求的真实 BF16 draft logits 对照失败，未进入吞吐计时。[起草整网](validation/pypto-qwen38/tp2-round6-20261201/draft-reduction-rms-serving.json)

采样延迟归一化在 61 卡 2/7 的 K8 七候选、512 上下文的真实请求中等输出、接受记录和最终 RNG 一致。temperature=1 Top-K8 的单／双请求变化 −6.10%／+0.46%，无过滤双采样用例 +3.26%，Top-K8/greedy 混合 +0.12%。整网收益缺乏稳定性，保留原路径。[采样整网](validation/pypto-qwen38/tp2-round6-20261201/sampled-lazy-normalize-serving.json)

## 复用双向通信窗

61 卡 2/7，90 MiB BF16 Q/O 传输和 rank 1→0 的 9216×128 FP32 GDN 状态切片交替提交。分别用 NaN 清目标缓冲后核对两类数据逐位一致。冷启动累计从 6.845 降到 3.020 s。稳定态分别约 1.14 和 5.4 ms，独立和共享方案差异在 0.03 ms 内。线上版本保留原 GDN 状态索引和相同 FP32/BF16 形状。[正反向通信台架](validation/pypto-qwen38/tp2-round6-20261201/shared-bidirectional-window.json)

61 卡 2/4，BF16 27B，last-4、K8 三候选、512 上下文、每 4 轮更新且每步发布。共享与独立通信窗各执行 20 次更新和发布，单／双请求、temperature=0/1 的输出、训练统计和两 rank 十组 BF16 bank 哈希一致。预热后吞吐为独立 20.24、共享 20.28 tok/s。共享配置首次读历史约 3.12 s，随后首次经同一窗口发送参数约 15 ms。独立配置在该进程里复用了已预热的参数发布窗口，冷启动总时长采用独立台架的测量。[整网对照](validation/pypto-qwen38/tp2-round6-20261201/shared-bidirectional-serving.json)
