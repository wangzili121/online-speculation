# Qwen3.8-27B Orthrus TP2 优化与验证

部署的 serving 入口、核函数和启动参数见模型 fork `ebcd12b`。部署文档固定了包含正反向、在线反馈和权重发布的学习器版本。表中吞吐使用 serving `e0e0a7f`，来自同一对 A2、BF16 27B、512 总上下文、12 条 GSM8K 各 64 token 的 greedy 对照。所有输出逐 token 匹配 AR。[部署代码](https://github.com/wangzili121/Qwen3.8-27B/commit/29f5b84)

| 路径 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: |
| AR | 22.19 | 42.11 |
| 原生 MTP3 | 66.89 | 109.20 |
| 全层 head，独立 K4 三候选 | 32.96 | 59.53 |
| 全层 head，实测最佳宽度 | 36.37（K8 五候选） | 62.42（K8 七候选） |
| last-4 suffix 冻结 head，K8 三候选 | 29.78 | 54.25 |
| 同一 suffix 持续 last-4 更新 | 28.41 | 48.44 |

约 4.5 个草稿 token 的受控回放为 59.54／101.56 tok/s。保持相同输出数量和回放轨迹，分别需要每次验证周期再省约 10.26／7.36 ms 才能持平 MTP3。该点起草每调用约 43.36／45.75 ms，验证约 48.36／56.82 ms，回滚约 0.38／0.74 ms。约六个接受 token 的回放超过 MTP3，两种接受长度的数值须与真实 head 结果一起解读。[宽度扫描](#发布版原生基线与-k8) · [接受数回放](#k8-高接受数回放) · [在线对照](#同卡在线更新对照)

## Draft 权重梯度调度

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

## 八行验证与在线教师反馈

教师反馈按 verifier 实际输出跨度读取对应请求的两份词表分片。八行验证允许一次收到长于四行的连续前缀，学习器按最多四行分段拼接并上传，沿用已登记的反馈缓冲。训练监督仍截在该草稿块的可用前缀内。

61 卡 0/4、真实 BF16 27B、512 上下文、K8 七候选和受控六个接受前缀，每四轮更新 last-4 并逐步发布。每组四条输入，各生成 48 token。四行与八行 verifier 在单／双请求各完成七次更新和发布。生成结果、完整教师张量哈希以及非耗时更新记录一致，覆盖第二个请求的七行教师反馈。验证调用分别从 56 降到 28、从 28 降到 14。该组包含教师读回审计及受控草稿，不作为真实 head 的吞吐结论。[在线教师原始数据](validation/pypto-qwen38/tp2-round6-20261201/wide-teacher-online-serving.json)

## 同卡在线更新对照

111 卡 5/7，沿用 AR 和 MTP3 的相同基模、512 上下文及 12 条 GSM8K，各生成 64 token。固定和在线组均从相同 last-4 suffix head 开始，K8 三候选，每 16 个请求轮更新，四步发布一次。预热后计时保留在线反馈、训练和权重发布，全部输出逐 token 匹配 AR。每个并发档执行 16 次训练和四次发布。

| 路径 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: |
| AR | 22.19 | 42.11 |
| 原生 MTP3 | 66.89 | 109.20 |
| 冻结 suffix head | 29.78 | 54.25 |
| 同起点在线更新 | 28.41 | 48.44 |

平均接受数由 1.802／1.798 增至 1.848／1.833。本组请求长度下，在线相对冻结慢 4.59%／10.70%，相对 AR 快 28.02%／15.03%。[逐请求输出及阶段耗时](validation/pypto-qwen38/tp2-round6-20261201/rowwise-matched-online.json)

## 混合批发布回归

61 卡 6/7 的实际 K8 七候选开关覆盖固定种子的纯采样和双温度混合请求。三个用例的逐 token 输出和最终 RNG 一致，验证调用分别为 11→11、12→11、13→10。最后一组使用受控 greedy 长前缀，核对采样请求与八行 greedy 请求落入同次验证调用。性能比较采用关闭跟踪后的交错记录。[正式开关回归](validation/pypto-qwen38/tp2-round6-20261201/k8-mixed-production.json)

## 八行在线与混合批发布回归

167 卡 2/3，真实 BF16 27B、512 上下文、K8 七候选、每四轮更新 last-4 并逐步发布。四条输入各生成 48 token，greedy 使用受控六个接受前缀，采样请求按真实 draft 分布以 temperature=1、Top-K8 提案。四行和八行 verifier 的逐 token 输出、最终采样 RNG、完整教师张量哈希和非耗时更新统计一致。

| 请求 | 四行→八行验证调用 | 每组训练与发布 |
| --- | ---: | ---: |
| 单 greedy | 56→28 | 7 |
| 双 greedy | 28→14 | 7 |
| greedy 和采样混合 | 44→31 | 11 |

混合组实际执行 13 次包含八行 greedy 和至多四行采样的同批验证，并从八行输出的第二个槽位采集教师分片六次。测试包含审计读回，吞吐结论沿用关闭审计的同卡基线。部署要求具备八行教师反馈能力的学习器，默认四行仍按既有契约加载。[发布候选原始数据](validation/pypto-qwen38/tp2-round6-20261201/wide-verifier-release-mixed-online.json)

## 逐页长历史 Attention 台架

512/1024 固定核在每个 query head 内物化完整 score slab，再做归一化。长历史候选把片上 score 固定为 16×128，第一遍逐页累计全局最大值和归一化分母，第二遍用同一全局分母计算概率，转成 BF16 后按页累加 PV。和短核同样只读目标 KV，临时双向块留在本轮草稿。

111 卡 7 单卡模拟 TP2 的一个分片，12 个 Q 头、2 个 KV 头、每头 256、128-token 页。2048/16、4096/16 和 4096/32 三个布局共 21 个用例，覆盖打乱物理页、页尾、跨页和一行有效输出。所有输入逐位未变，相对同 BF16 舍入的 Torch 参考最大绝对误差 0.0002442。满长度附近，两遍方案的整次独立调用约 1.03–1.36 ms，含主机提交与运行时日志。此处报告独立算子的精度，完整 27B serving 和单遍性能对照另行验证。[独立实机结果](validation/pypto-qwen38/tp2-round6-20261201/paged-streaming-attention-two-pass.json)

同卡交错对照增加单遍 online softmax。它在每页更新最大值、分母和 FP32 加权输出，页内未归一化权重先舍入成 BF16，最终输出再除以全局分母。相同 21 个输入中，两遍与单遍均通过 Torch 原生舍入参考和 FP32 SDPA 容差，输入逐位不变，两版 BF16 输出的最大绝对差为 0.00097656。满 2048/16、4096/16、4096/32 的整体独立调用分别为 860.39→844.74、928.27→914.24、1040.38→1022.99 μs，下降约 1.5%–1.8%。单遍仍将每个 head 的历史串行扫描，下一轮应把长历史分段并行，再合并全局统计量。短历史保留已验证的原生舍入路径。[交错 A/B 原始数据](validation/pypto-qwen38/tp2-round6-20261201/paged-streaming-attention-one-vs-two.json)

## 在线起草有效行通信

61 卡 6/7，512 上下文、K4 三候选、last-4 suffix。单请求为 4/16 个实际／物理行，双请求每条为 4/8 行。与此前相同的 12 条 GSM8K 各生成 64 token，每组 16 次更新、四次发布。剪除填充行 TP 通信后，两组的有效训练输入哈希、全部 token、接受统计和非耗时更新记录一致。

| 请求 | 吞吐 tok/s | 起草累计秒 |
| --- | ---: | ---: |
| 单请求 | 28.12→28.72 | 11.819→11.412 |
| 双请求 | 48.61→49.00 | 6.211→6.087 |

分别提速 2.12% 和 0.81%。静态块宽为 4 时启用已验证的短块在线路径，其他在线块宽沿用原通信形状。[完整对照记录](validation/pypto-qwen38/tp2-round6-20261201/online-active-draft-rows.json)


## 长历史分段并行

将同一 query head 的长历史拆为独立分段。每段输出最大分数、归一化分母和 FP32 加权值，合并核按全局 softmax 缩放这些量。111 卡 7、同一 TP2 分片布局、21 个用例，比较串行一遍、串行两遍和 256/512/1024-token 分段。所有候选读缓存逐位不变，通过同 BF16 舍入的 Torch 参考及 FP32 SDPA 容差，和两遍对照的最大绝对差为 0.00097656。

| 形状，满上下文 | 串行一遍 μs | 1024-token 分段 μs |
| --- | ---: | ---: |
| 2048 上下文、16 查询行 | 825.5 | 840.5 |
| 4096 上下文、16 查询行 | 892.4 | 865.4 |
| 4096 上下文、32 查询行 | 997.5 | 958.9 |

4K 的调用下降 3.0%–3.9%；2K 这一点无收益。整网候选对已验证的短上下文沿用原内核，1025–2048 使用两遍逐页，超过 2048 选择 1024-token 分段。独立算子的吞吐与精度不能代替实机端到端验证。[分段对照](validation/pypto-qwen38/tp2-round6-20261201/paged-streaming-attention-split.json)

## 起草与验证的共享 MLP 权重台架

111 卡 7，模拟一个 TP2 rank 的 64 层 MLP，4 组 BF16 权重轮换，共两路各 16 物理行、8 个有效行。比较两次 M16 与一次 M32，均含 NZ Gate/Up、SwiGLU 和 Down。活跃行的 5,242,880 个 FP32 和 BF16 输出逐位一致，台架中位耗时为 16.17→9.43 ms。该值模拟同层、两路输入均已就绪时的权重读取复用，不外推为 serving 收益。单请求的验证依赖起草输出；满双并发的现行实现已在各阶段分别合批。若为不同请求交错起草和验证，还须对实际批聚合率、阶段数量及等吞吐下的等待延迟单独验证。[共享 MLP 台架](validation/pypto-qwen38/tp2-round6-20261201/paired-draft-verifier-mlp.json)

## 1024 上下文八行验证与投影预取

61 卡 6/7，输入 513/647/769/899 token，生成 48 token，真实 27B BF16，K8 七候选。混合批使用受控 greedy 接受前缀和真实 temperature=1/Top-K8 请求。逐 token、最终 RNG、完整在线教师哈希和非耗时更新记录一致。单／双 greedy 的验证调用为 56→28／28→14，分别执行 7／6 次 last-1 更新；混合批 45→33，各执行 11 次 last-1 更新。

同进程固定头 A/B 中，两种预取模式的完整 draft logits 审计哈希逐位一致。单／双请求累计起草 2.893→2.832／1.540→1.516 s，包含长提示预填充的吞吐为 23.31→23.58／34.78→34.72 tok/s。各组输出均匹配同进程 AR。八行验证在 512 和 1024 下均可显式启用，投影预取只影响当前 M16 草稿路径。[整网对照](validation/pypto-qwen38/tp2-round6-20261201/1024-wide-verifier-prefetch-serving.json)

单独采集 647-token 输入后一个设备起草和一次八行验证，采集时间未计入吞吐。两条有完整名称的基线起草设备轨跨度 40.92／41.60 ms。按不重复累加并行 block 的时间段计，投影约 15.55–15.62 ms，MLP Gate/Up 约 12.22–12.27 ms，双向 Attention 约 0.72–0.75 ms，TP 归约约 2.93–3.83 ms。编译器把预取和 verifier 的部分设备标签变为函数编号，保留这两条路径的总窗口，未按匿名名字归因。时间线不能证明 MTE2 或 Cube 已饱和。[设备时间线汇总](validation/pypto-qwen38/tp2-round6-20261201/1024-wide-verifier-device-spans.json)

## M16 投影权重布局台架

111 卡 7，模拟 TP2 的单 rank，共 64 层，4 组权重轮换。比较两种 BF16 权重布局下的 M16 Attention 输出投影（5120×3072）和 MLP 下投影（5120×8704）。保留 K512 分块、两级预取和 FP32 累加。两组各 5,242,880 个 FP32 元素逐位一致，转 BF16 后也逐位一致。独立调用合计中位耗时由 4.970 降到 4.358 ms（约 12.3%，0.612 ms）。台架在加载前分别布局权重。整网中 MLP 下投影与主模型共享，只考虑可共用的存储方案，避免放入一份额外的整层权重。验证器和整体吞吐收益仍需整网实测。[投影原始 A/B](validation/pypto-qwen38/tp2-round6-20261201/draft-output-down-nz.json)

保持部署版 ND 权重布局，单 rank 用实际 TP2 M16 形状测试 64 层输出投影和 MLP down 的 N 轴分块及预取深度。128 列两级、128 列三级、64 列两级、64 列三级的八次轮转计时中位数分别为 5.014、4.986、5.157、5.148 ms。每个矩阵 5,242,880 个 FP32 输出及对应 BF16 值均逐位一致。128 列三级仅减少 0.028 ms，当前保留 128 列两级。[调度参数、精度和逐次时间](validation/pypto-qwen38/tp2-round6-20261201/draft-projection-panels.json)

167 卡 2/3 的独立 last-1 对照使用同一版 `e0e0a7f` TP2 服务和同一批 12 条 GSM8K 请求，每条 64 token，BF16、greedy、512 上下文、K8 三候选。单／双请求 AR 为 21.21／40.46，MTP3 为 65.02／108.05，冻结为 29.64／53.03，last-1 在线为 28.71／50.09 tok/s。冻结和在线从同一个 step160 后缀 head 开始，在线每 16 轮更新、每四步发布，每档共 16 次更新和四次发布。全部输出逐 token 一致。单／双请求平均接受数由 1.802／1.798 增至 1.841／1.844，反馈、计算和发布合计 1.377／1.353 s，占各自在线总耗时约 5.1%／8.8%。该短流中的接受数增量尚未抵消更新时间。[last-1 原始数据](validation/pypto-qwen38/tp2-round6-20261201/matched-online-last1.json) · [AR](validation/pypto-qwen38/tp2-round6-20261201/matched-online-last1-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round6-20261201/matched-online-last1-mtp3.json)

在保留共享 NZ 权重和 K256 累加次序的前提下，比较 64 层起草 M16 Gate/Up，单层输入 `[16,5120]`、Gate/Up 权重 `[1,17408,5120]`、输出 `[16,8704]`。部署版、复用 verifier 的 valid-shape/bypass 版、单 N256 批取 Gate/Up 版的八次轮转中位数分别为 5.800、6.791、5.963 ms，8,912,896 个 BF16 输出全部逐位一致，保留部署版。[配置、精度、逐次计时](validation/pypto-qwen38/tp2-round6-20261201/draft-mlp-gate-up.json)

将 111 卡 5/7 的同版短上下文受控对照固定在 768 个输出 token、K8 五候选及观察到的接受数与调用次数。单／双请求 Orthrus 距 MTP3 的差值折算为每次验证调用 10.26／7.36 ms。只优化起草时分别需要减少累计起草时间的 23.7%／16.1%，同时等比例优化起草和验证时需要减少 11.2%／7.2%。回滚实测仅占每次 0.38／0.74 ms，独立消除回滚不足以追平。该换算复用同卡记录中的累计主机计时，实际 head 和更长上下文的收益需要独立实测。[预算和归一化口径](validation/pypto-qwen38/tp2-round6-20261201/orth-k8-mtp3-gap.json)

起草 GDN 的 A/B 门控投影合并为一次 Cube 计算，再在同个混合核上完成 decay/beta。111 卡 7，48 层、M16、输入宽 5120、每 rank 的 24 个值头按 32 列计算，权重采用部署的 128 列 padding。从外层调度计时，现版、原生 BF16 alpha 路径、保留 FP32 alpha 的融合候选中位数是 0.993、0.857、0.856 ms。融合候选保留两处投影的 BF16 舍入以及原 decay/beta 计算，两个张量各 24,576 个 FP32 值逐位一致。直接复用原生 BF16 alpha 路径会改变 decay。仅将保留 FP32 alpha 的实现送入 27B 整网对照。[GDN 门控融合实测](validation/pypto-qwen38/tp2-round6-20261201/draft-gdn-ab-parameters.json)

固定 head 的 prefill 复用与调度回归分别在 167 的双卡完成。Cache 对照使用 255-token 公共前缀，两个续接请求 313／306 token，各输出 32 token。AR／Orthrus、单／双请求、缓存开／关八组逐 token 一致，启用时每组命中两个前缀并复制两次共享的部分 KV 页。短前缀试验中缓存开启时的 Orthrus 端到端耗时增加，候选默认关闭。异步对照包括 120／230／305／444-token 输入及 17–40-token 输出，greedy 与 temperature=1 Top-K8 在同步／异步间 token、最终 RNG 状态和验证次数一致。设备位置推导输出预算的实现已提交到 serving；异步与在线更新的组合仍在验证。异步对照的首次 greedy 路径含冷启动设备通信，保留原时间但不作为提速证据。[前缀缓存](validation/pypto-qwen38/tp2-round6-20261201/prefix-cache-fixed-head.json) · [异步调度](validation/pypto-qwen38/tp2-round6-20261201/asynchronous-fixed-head.json)

61 卡 6/7 完成 4096-token 最大长度的等并发 AR 对照。K8 七候选、固定 head、真实 BF16 27B、两请求各最多 64-token prefill 分块。输入 1023／2045／3083／4063 token，每请求输出 24 token。固定 head 和受控接受前缀的输出都逐 token 匹配同并发 AR。四个单请求和八个双请求的首个八行验证全词表 logits 逐位相同，覆盖真正双请求同批八行。较早的 prefill 分块试验在 AR 本身观察到 B1/B2 输出差异，本轮每请求的 prefill 分块明确配置且逐模式建立基线。该测试覆盖固定 head greedy 和跨页恢复，4K 培训与长上下文采样未计入验收。短输出下的报告吞吐包含完整长 prompt 的 prefill。[原始数据](validation/pypto-qwen38/tp2-round6-20261201/four-k-matched-verifier.json)

在线教师的两份半词表可直接在 rank 0 拼接，rank 1 通过通信缓冲传送选中行，rank 0 只写该反馈块的教师行。167 卡 0/1 实测，输入每 rank `[128,124160]` BF16，目标 M16/M32，1／2／4 行与交错地址八组和 CPU 拼接逐位一致，非目标行保留原字节。两行采集稳态中位数从 1.59–1.63 ms 降至 1.10–1.17 ms，四行从 2.54–2.60 ms 降至 1.14–1.43 ms。单行原路径为 1.01–1.21 ms，比直传快。首次通信启动另记 118／836 ms。整网候选在预热之后仅让两行及以上走直传，原有 teacher 温度和单行路径保留。[精度、形状和逐次时长](validation/pypto-qwen38/tp2-round6-20261201/teacher-transfer.json)

4K 起草 Attention 的分段 kernel 尝试在同一 tile 中让两个 query head 复用一次分页 K/V 加载，仍分别维持原来的 softmax 统计和加权累加。111 卡 7，两个物理块宽 16／32、每 rank 12 query heads／2 KV heads、256 head dim，14 个跨页和近 4K 用例与部署版逐位一致。最长两个 case 在 16 行时约慢 1.2%–3.6%，32 行时相差不到 1%，部署保留原版。另用 4K/K32 生成了四个 A2 binary；本组 32 行 Attention 仅算子级验收。[分页 KV 复用对照](validation/pypto-qwen38/tp2-round6-20261201/gqa-long-history-pair.json)

last-1 的 Q/O 发布走两个非活跃 rank 分片。用现有卡内复制写 rank 0，再经既有通信算子写 rank 1，其余较小参数仍走主机路径。167 卡 2/3 从同一个 step160 后缀重置 Adam，以真实 27B BF16、512 上下文、K8 三候选、8 条请求各 64 token 做同 worker 对照。每 8 轮训练一次、每两步发布。Greedy 输出与 AR 逐 token 一致，22／21 次更新、11／10 次发布的非计时统计及终态 12 个分片哈希完全一致。单／双请求平均发布从 54.93／53.20 ms 降到 13.32／13.28 ms，持续在线吞吐 27.48→28.10／47.21→48.92 tok/s。独立初次通信预热 3.13 s，未加入稳态吞吐。60 项学习器与 18 项 standalone Orthrus 测试通过。[输出、权重与逐步计时](validation/pypto-qwen38/tp2-round6-20261201/last1-peer-publication.json)

GDN 门控融合完成 61 卡 6/7 的真实 BF16 27B 对照。512 总上下文、全层 head、K8 七候选、12 条 GSM8K 各生成 64 token。单／双请求的起草累计时间从 9.763／5.495 s 降到 9.729／5.482 s。完整吞吐为 36.448→36.543／62.526→62.654 tok/s。六次起草共 63 行完整 BF16 词表 logits 的摘要一致，输出逐 token 匹配同并发 AR，接受、拒绝和调用统计不变。收益不足 0.3%，当前保留原部署路径。[整网对照](validation/pypto-qwen38/tp2-round6-20261201/draft-gdn-ab-serving.json)

last-1 跨卡发布通过后，fork `ebcd12b` 接入原有 `--orthrus-peer-publication 1` 开关，并固定包含同版学习器的提交。两仓的回归保持 K4/K8 的默认路径、last-4 和固定 head 的 4K 配置。[部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/ebcd12b)

Online learner 的最后一层历史可以通过两个 rank 直接组装到 rank 0。物理页每段 128 token、每 rank 两头 256 维，512/1024 上下文各 11 个历史长度覆盖 空历史、15/16-token 对齐、127/128 跨页及满页。所有 key/value 输出含末尾清零与原 gather + 主机缓冲路径逐位一致。采用部署的持久窗口且复用通信 credit 时，累计中位数分别为 2.927→1.312 ms 和 3.957→1.482 ms，首次通信约 0.82 s 单列。默认每次重置窗口的台架会反向变慢，保留该数据以明确运行时条件。1024 的真实在线对照将该路径和两行以上教师直传一起验证。[持久窗口结果](validation/pypto-qwen38/tp2-round6-20261201/attention-history-transfer.json) · [窗口重置对照](validation/pypto-qwen38/tp2-round6-20261201/attention-history-transfer-reset.json)

在 111 卡 7 将投影测试从四组旋转权重扩到 64 组独立权重。M16 BF16 输出投影 `5120×3072` 的 ND/NZ 为 2.594/2.260 ms，MLP down `5120×8704` 为 5.787/5.064 ms，两类各 5,242,880 个 FP32 输出逐位一致。四组权重复用时分别为 1.679/1.654 ms 与 3.560/3.187 ms。独立权重对照隔离了重用差异，两项总节省约 1.06 ms 属于算子台架；共享 MLP down 若换布局需要主模型同时消费该布局，不能将重复存储产生的配置与现有服务直接比较。[独立权重、时长和精度](validation/pypto-qwen38/tp2-round6-20261201/draft-projection-distinct.json)

教师 logits 直传完成 167 卡 2/3 的真实 27B 同 worker 对照。512 上下文，step160 后缀，last-1，K8 三候选，8 条 GSM8K 各输出 64 token。各并发分别比较原主机路径与两行以上直传，并检查每次非计时更新统计以及两个 rank 的 12 个最终头权重哈希。输出与同并发 AR 逐 token 一致，记录和哈希完全相同。单／双吞吐 27.365→27.443／47.007→47.153 tok/s，累计采集计时 142.2→133.4／133.8→123.1 ms。该收益小于 0.4%，先与 1024 的历史直传合测。[真实在线对照](validation/pypto-qwen38/tp2-round6-20261201/teacher-transfer-serving.json)

## K32 长上下文与在线调度回归

61 卡 6/7，真实 27B BF16 TP2，固定全层 head，物理 K32、最多 31 个候选，4096 总上下文。输入 1023、2045、3083、4047 token，每条输出 48 token。真实起草和受控长接受前缀在单／双请求下分别与同并发 AR 逐 token 一致。首轮 4 个单请求和 8 个双请求的八行验证全词表 logits 逐位一致。temperature=1、Top-K8 固定种子下，配置 verifier 上限为 4 或 8 的输出和 RNG 状态一致。采样请求仍走每请求最多四行的验证路径，本轮也只覆盖固定 head 的长上下文。[K32 原始数据](validation/pypto-qwen38/tp2-round6-20261201/four-k-k32-matched-verifier.json)

61 卡 0/1，真实 27B BF16 TP2、512 总上下文、K8、last-1，四对请求各生成 32 token，包含共享 255-token 前缀的 greedy 和 temperature=1 Top-K8 请求。同步基线、单开异步、单开前缀缓存、两者同开均输出相同 token 和 RNG 状态，均执行 47 次验证、11 次更新、5 次发布。单开异步的逐步 loss、梯度范数和裁剪系数与同步完全一致。启用前缀缓存后命中 6 次、淘汰 10 次，逐步 loss 和梯度范数与同步有差异，最大绝对差分别为 0.004621 和 0.22861。带前缀缓存的在线配置暂不开放，下一步对照缓存命中前后的模型状态和训练反馈。[在线调度原始数据](validation/pypto-qwen38/tp2-round6-20261201/online-scheduler-parity.json)

## 起草输入投影的合并与布局

111 卡 7，按 TP2 单 rank 的实尺寸以独立权重重放 48 层 GDN QKV/Z 和 16 层 Full Attention Q/K/V。物理 M16、BF16 输入及输出、K5120、128 列分块、K512 两级预取和相同 FP32 累加。三种方案每种 12 次交错计时，全部 8,126,464 个 BF16 输出逐位一致。

| 48／16 层投影序列 | 拆分 ND ms | 合并 ND ms | 合并 NZ ms |
| --- | ---: | ---: | ---: |
| GDN QKV/Z（5120、3072） | 4.528 | 4.491 | 3.901 |
| Full Attention Q/K/V（6144、512、512） | 1.871 | 1.834 | 1.751 |

两类合计节约约 0.747 ms。仅在 ND 合并两个序列，合计只减少约 0.073 ms。后续拟在加载时只重排 Orthrus 专属权重，再分别检查真实图里的中间张量布局、前向 logits 和端到端起草计时。该台架保留相同总参数字节，跑分不含启动前打包。[逐轮数据](validation/pypto-qwen38/tp2-round6-20261201/draft-input-projection-nz.json) · [台架源码](validation/pypto-qwen38/tp2-round6-20261201/draft-input-projection-nz.py)

## 1024 上下文的双 rank 在线反馈

167 卡 2/3，真实 BF16 27B，step160 后缀 head，last-1，K8 三候选，8 条 553–833-token 输入各输出 64 token，每 8 轮更新、每两步发布。同 worker 交错对照原采集与直写方案。直写将最后一层分页 KV 汇入 rank 0，对至少两行的教师 logits 在设备上拼接两个半词表。原先实机接口的三维历史形状已改为学习器的二维缓冲。

| 并发 | 完整流 tok/s | 累计反馈 ms | 更新／发布次数 |
| --- | ---: | ---: | ---: |
| 1 | 22.237 → 22.342 | 197.60 → 95.70 | 21／10 |
| 2 | 33.177 → 33.401 | 180.35 → 86.65 | 20／10 |

每个对照组生成与同并发 AR 逐 token 相同，两种反馈方式的逐步训练统计及最终 12 个发布分片哈希一致。首次通信在计时前预热。稳态反馈耗时约降低 52%，端到端提升 0.47%／0.67%。[形状、输出、权重哈希和逐步计时](validation/pypto-qwen38/tp2-round6-20261201/direct-feedback-1024-serving.json)

## ebcd12b 同卡原生基线

61 卡 6/7，TP2 BF16，12 条 GSM8K，输入 38–124 token、每条生成 64 token，512 上下文、greedy。原生 AR 单／双请求 22.19／41.92 tok/s，MTP3 为 66.97／111.18 tok/s。相同并发下的输出全部逐 token 一致。本节只记录已完成的原生对照，Orthrus 各块宽使用同一对卡继续测试。[AR 原始数据](validation/pypto-qwen38/tp2-round6-20261201/ebcd12b-native-ar.json) · [MTP3 原始数据](validation/pypto-qwen38/tp2-round6-20261201/ebcd12b-native-mtp3.json)

GDN 的首次融合接线在下游消费跨列切片时出现数值差异。修订版由同一次 NZ 投影直接写入两个连续输出，分别为 M16×5120 的 QKV 和 M16×3072 的 Z。111 卡 7 单层探针覆盖单块 16 行、双块各 8 行，以及历史槽 0/1 和 3/29。实际消费投影的卷积、归一化与门控共 524,288 个 BF16 元素逐位一致。四组十次交错的单层中位调用约 0.855–0.867 ms，差异低于 0.5%。该探针用于验证布局和下游读取，整网 A/B 决定是否采用融合布局。[下游探针逐次结果](validation/pypto-qwen38/tp2-round6-20261201/draft-gdn-qz-consumers.json)

同一轮的独立 K4 三候选使用全层训练 head，已完成 61 卡 6/7 的同候选数对照。各组逐 token 匹配同并发 AR。下表分项以 Orthrus 的实际 verifier 调用数归一化，包含调度层计入各阶段的时间。

| 并发 | AR tok/s | 原生 MTP3 tok/s | Orthrus K4 tok/s | Orthrus 起草／验证／回滚 ms 每次验证 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 22.19 | 66.97 | 33.16 | 41.50／47.83／0.92 |
| 2 | 41.92 | 111.18 | 60.09 | 43.27／53.01／1.27 |

Orthrus 接受 499／499 个草稿 token，原生 MTP3 接受 532／531 个。在保持这组实际验收轨迹、输出和调用次数不变的情况下，Orthrus 还需要平均每次验证周期节省 46.23／45.53 ms 才能追平。现有回滚只占不到 1.3 ms。这个差距针对相同三候选和当前 head，宽块和更高接受率分别记录。[同候选数 Orthrus 原始数据](validation/pypto-qwen38/tp2-round6-20261201/ebcd12b-orth4.json)

## 16 行验证的数值回归

167 卡 2/3，真实 BF16 27B、TP2、512 总上下文，物理 K32 的候选配置。用相同的输入逐 token 执行 target，再与实际一次验证最多 16 行的调用对照。七组形状覆盖单请求、双请求混宽、历史 31–498 token、跨 KV 页、完整提交和保留 1–15 行后的拒绝。134 行全词表 BF16 logits、10 组提交或回滚后的 KV/GDN 状态、10 行续写 logits 全部逐位一致。当前验证器仅把纯 greedy 的每请求上限放宽到 16，采样请求的每次上限仍为四行。固定 head 的 8／16 行端到端对照另测实际接受轨迹和长前缀回放。[形状与逐行数值](validation/pypto-qwen38/tp2-round6-20261201/sixteen-row-verifier-parity.json)

### K8 real head and controlled acceptance

BF16 27B on the same A2 pair (TP2), release `ebcd12b`, context 512, 12 GSM8K requests with 64 output tokens each. Greedy outputs exactly match both native baselines in every row. Controlled acceptance invokes the actual draft and replaces its candidate IDs before verification. Its rate measures runtime capacity at the indicated acceptance, rather than the learned head's accuracy.

| K8 candidates | Source | B1 tok/s | B2 tok/s | B1/B2 accepted per request round |
| --- | --- | ---: | ---: | ---: |
| 3 | Trained head | 32.68 | 58.73 | 1.972/2.004 |
| 5 | Trained head | 36.32 | 62.58 | 2.255/2.238 |
| 7 | Trained head | 36.11 | 62.25 | 2.284/2.281 |
| 5 | Controlled | 59.50 | 100.81 | 4.478/4.449 |

AR is 22.19/41.92 tok/s and MTP3 is 66.97/111.18 tok/s. Controlled B1/B2 execute 138/72 verifier calls. Their draft/verify/restore totals per verifier are 42.86/48.71/0.39 and 45.49/57.43/0.80 ms. At those call counts and with the measured prefill and serving overhead, reaching MTP3 would require saving 10.44/9.87 ms per verifier. Device profiling uses a separate untimed run.
[Raw K8 data](validation/pypto-qwen38/tp2-round6-20261201/release-ebcd12b-k8.json)

### Deployment entry for device feedback

The actual serving option combines paged history gathering and reached teacher rows on learner rank 0. A2 TP2 with 1024 context, K8/three candidates, last-1, and inputs of 553–833 tokens tested both B1 and B2. The released entry matches the preceding device reference's generated tokens, all non-timing update records, and the final 12 head shards. There were 21/20 updates and 10 publications per batch size. This regression is an integrity check. The matched in-process host/device effects are recorded separately above.
[Serving integration data](validation/pypto-qwen38/tp2-round6-20261201/1024-device-feedback-serving.json)

### Prefix diagnostics with last-4

On A2 TP2 (context 512, K8/three candidates, 313-token inputs sharing a 255-token prefix), enabling prefix reuse produced seven hits. Of eight output sequences one sampled sequence changed at generated index 21, even though the RNG states matched. The first two losses differed (0.315029 vs 0.316262 at step 1); 10 vs 11 updates completed and final shards differed. This is why prefix reuse remains disabled in the deployment configuration pending isolation from training. The counters here compare prefix reuse on and off with asynchronous scheduling disabled.
[Diagnostic data](validation/pypto-qwen38/tp2-round6-20261201/last4-prefix-diagnostic.json)

### Sixteen-row serving with K32

A2 TP2 on cards 2/4, BF16 27B, 512 context, K32/31 candidates, same head and 12 GSM8K prompts with 64 generated tokens in each measured arm. Eight and sixteen target rows run in the same serving process. All greedy outputs match the local AR reference. Temperature 1 / Top-K 8, including a mixed greedy/sampling batch, returns identical tokens and generator state with either configuration. The replay measurements still execute the draft and control only its proposed IDs.

| Acceptance | B1 eight / sixteen rows, tok/s | B2 eight / sixteen rows, tok/s | B1 / B2 call counts |
| --- | ---: | ---: | ---: |
| Trained head, ~2.3 | 32.736 / 32.018 | 51.682 / 48.402 | 229 / 121, unchanged |
| Replay, ~4.5 | 53.076 / 51.740 | 84.266 / 78.009 | 138 / 72, unchanged |
| Replay, ~14.7 | 99.537 / 130.649 | 158.233 / 192.703 | 96→48 / 48→24 |

Widening the first verification costs more if the useful prefix normally fits in eight rows. At ~14.7 acceptance, it halves target passes and yields +31.26% / +21.78% on B1/B2. These observations support testing a per-request width selection policy before changing runtime defaults. The sixteen-row candidate is not part of the deployed release.
[Serving output and counters](validation/pypto-qwen38/tp2-round6-20261201/sixteen-row-verifier-serving.json)

### K16 at the released verifier width

On the same cards and release as the earlier K4/K8 runs, the trained head proposed up to 15 candidates from K16. B1/B2 reached 35.21/59.14 tok/s, accepting 2.298/2.310 tokens per request-round and making 228/121 target verifier calls. Outputs exactly equal the native AR and MTP3 baselines. K8 with five candidates remains faster on this 12-request GSM8K stream. The deployed verifier retains eight physical rows per greedy request in this test.
[Raw K16 data](validation/pypto-qwen38/tp2-round6-20261201/release-ebcd12b-k16.json)

### Exact rollback with GDN update operands

The wide verifier candidate stores the first full recurrent snapshot and the subsequent FP32 decay, key and delta operands. A rejection reconstructs the reached prefix with the original arithmetic and leaves the convolution and paged KV contracts unchanged. Nine actual dual-card 27B layouts cover 8- and 16-row calls, transitions across 128-token pages and one through fifteen accepted positions. All 155 full-vocabulary BF16 logits rows, 13 retained KV/GDN state groups and 13 continuation logits rows match token-by-token target AR. The numerical result precedes an independent same-card timing comparison of verify plus rollback.
[Raw parity data](validation/pypto-qwen38/tp2-round6-20261201/gdn-replay-verifier-parity.json)

### Last-4 scheduling and prefix isolation

A2 TP2, context 512, K8/three candidates, two 313-token prompts sharing a 255-token prefix. With prefix reuse disabled, synchronous and asynchronous scheduling had the same token sequences, sampling RNG states, all non-timing training records and final TP head shards. Each arm performed 10 updates and five publications. Prefix reuse alone was sufficient to change two of the four sampled sequences with the head frozen. The two conditions had identical frozen head shards. This explains why the combined prefix and online result needs a separate target-prefill control.
[Isolated arms](validation/pypto-qwen38/tp2-round6-20261201/last4-scheduler-isolation.json)

The device-trace fixture uses one stateful dispatch with dependency and timing capture enabled together. The normal two-pass L3 profiler runs the graph and timing passes against the same mutable target state. Using one dispatch also allows a separate clean output check. Collected device spans are diagnostic and are kept outside matched throughput timing.
[Trace fixture](validation/pypto-qwen38/tp2-round6-20261201/matched-device-trace.py)

### Same-release width sweep completed

The fixed head, greedy BF16, 512-token-context sweep ran all modes on the same
two A2 devices and the same 12 GSM8K requests. The target generation matches
AR token-for-token in every arm, including MTP3 and all Orthrus widths.
Tok/s includes service and prefill time. K includes the anchor.

| Mode and proposal count | B1 tok/s | B2 tok/s | Accepted tokens per request-round (B1/B2) |
| --- | ---: | ---: | ---: |
| AR | 22.19 | 41.92 | — |
| MTP3 | 66.97 | 111.18 | — |
| Orthrus K4/3 | 33.16 | 60.09 | 1.972/2.004 |
| Orthrus K8/3 | 32.68 | 58.73 | 1.972/2.004 |
| Orthrus K8/5 | **36.32** | **62.58** | 2.255/2.238 |
| Orthrus K8/7 | 36.11 | 62.25 | 2.284/2.281 |
| Orthrus K16/15 | 35.21 | 59.14 | 2.298/2.310 |
| Orthrus K32/31 | 32.86 | 52.79 | 2.284/2.295 |

The three-candidate comparison uses K4 against native MTP3. K8/five candidates
is the fastest measured configuration for this head at either concurrency.
K32 draft time per verifier call is 52.64/64.08 ms, versus 42.85/45.17 ms at
K8/five. The wider block makes nearly no additional matches on this stream.
The fixed-head result is 45.77%/43.71% below MTP3. In the separate controlled K8
run, the full existing draft still executes and proposed IDs are injected
before verification. At acceptance 4.478/4.449, the gap is 11.16%/9.32%.
Temperature 1 / Top-K 8 is a separate same-card run. Its smoke gate compares
a reproducible seed against the same backend; different methods can consume
draws in different orders.
[Summary](validation/pypto-qwen38/tp2-round6-20261201/release-ebcd12b-summary.json)
· [Raw K32 data](validation/pypto-qwen38/tp2-round6-20261201/release-ebcd12b-k32.json)

### GDN backward adjacent-state reuse

The learner's original serialized VJP reads both (S_t) and (S_{t+1})
from the saved tape at each reverse step. The candidate carries the previous
iteration's (S_t) into the next iteration while retaining the FP32 saved
format and the derivative operations and their order. The standalone A2
microbenchmark used 48 value heads, 16 query heads, head dimension 128,
16-row value tiles and BF16 activations. It first ran the native GDN forward
to populate the tape. All VJP partials, reduced outputs and the unchanged
FP32 tape match exactly on 11 logical/physical-width combinations, with
eight interleaved timings per arm. The physical 16-row block at logical
width 16 changed from 1.284 to 1.244 ms and the physical 32-row block at
logical width 32 from 1.663 to 1.585 ms. Width 1 is neutral within this
measurement. The full last-4 learner comparison is a separate gate for
adopting this variant.
[Raw timing and benchmark source](validation/pypto-qwen38/tp2-round6-20261201/gdn-vjp-state-reuse/)

### Target prefill segmentation and prefix reuse

A state-only native AR probe on the same BF16 TP2 model used 313-token prompts
with a 255-token prefix. In both batch shapes, the restored state matched the
saved prefix, and copying the partially filled physical KV page preserved
the restored state. At the end of prefill, the cached route and an uncached
route forced to split 128/127/58 had the same KV/GDN state fingerprints.
The normal uncached 128/128/57 partition ended with a different fingerprint
for each request. This narrows the reproducible difference to target prefill
partitioning. The state-only result does not establish a final logit delta.
A separate run uses the compact-tail layout to read the final logits.
[State data](validation/pypto-qwen38/tp2-round6-20261201/prefix-prefill-state-parity.json)

### Rowwise TP reduction for the four-row verifier

Only the Orthrus M16 target calls with four-row snapshots select the candidate
kernel schedule. It reuses the rowwise TP reduction and fused residual/RMSNorm
schedule from the wider verifier. The ordinary AR, native MTP3 and eight-row
routes use their current paths.

The same worker served 12 identical 64-output-token GSM8K requests using
the same BF16 27B model, trained head and A2 TP2 cards 6/7. Its K4 configuration
proposed three tokens. B1 tested baseline then candidate and B2 used reverse
order. All greedy outputs matched AR. Both arms matched their round and accept
counts, 144 audited full-vocabulary verifier logits rows, and the same-seed
temperature-1/Top-K8 outputs and RNG state, including a mixed B2 batch.

| Metric | B1 original → rowwise | B2 original → rowwise |
| --- | ---: | ---: |
| End-to-end tok/s | 32.490 → 33.468 (+3.01%) | 59.860 → 61.728 (+3.12%) |
| Target time per verifier call | 48.515 → 45.385 ms (−6.45%) | 53.147 → 50.089 ms (−5.75%) |
| Verifier calls and accepted tokens | 253 / 499 in both arms | 129 / 499 in both arms |

The early fixed-head result is the throughput gate. The state rollback and
online learner acceptance use separate real-worker comparisons before
deployment.
[Raw same-worker data](validation/pypto-qwen38/tp2-round6-20261201/short-rowwise-tp2-serving.json)

真实四层后缀训练复验在 111 的 A2 卡 7 使用同一个工作区，分别从同一份 step160 head 重放 Adam。物理块 16 行、有效位置最多 16 个、上下文 512。五次更新与一次故意构造的无效更新的结果一致，覆盖约 4.55 亿参数和 6.37 GB 的 FP32 参数、优化器及 BF16 权重。每步总中位数从 184.69 到 185.18 ms，保留现有反向实现。将 GDN 的 Q/K 归一化在 value head 之间共享，物理 16／32 行的 11 个形状中全部逐位一致，前向与反向均未见稳定收益，保留现有实现。[四层训练结果](validation/pypto-qwen38/tp2-round6-20261201/gdn-vjp-last4-ab.json) · [共享归一化结果](validation/pypto-qwen38/tp2-round6-20261201/gdn-shared-qk-ab.json)

167 卡 2/3 的真实 27B GDN 回滚计时使用同一组权重、512 上下文、八至十六行的九组单／双请求布局，各重复六次。保留部分输入后重新递推可以节省快照存储，七组验证加恢复耗时增加 0.37–4.24 ms，另两组分别下降 0.25 和 2.39 ms。默认继续保存完整快照。[各布局及阶段耗时](validation/pypto-qwen38/tp2-round6-20261201/gdn-replay-timing-summary.json)

纯 AR 的 prefix 诊断补取了 compact tail 的真实全词表位置。167 卡 0/1，313-token 输入在单／双请求下，缓存前缀和同样切为 128／127／58 的无缓存路径，在预填结束时 logits 与状态逐位一致。普通 128／128／57 切块出现不同状态，最大的单个 logit 差约为 0.391。本例 greedy 首选保持一致。默认 prefix 支持继续等待独立的数值契约和验证。[修正后的完整探针](validation/pypto-qwen38/tp2-round6-20261201/prefix-prefill-compact-tail.json)

同卡最新完整吞吐对照的 K8 五候选，在约 4.5 平均接受数回放条件下，单／双请求的起草为 42.86／45.49 ms，验证为 48.71／57.43 ms，恢复加其余阶段为 1.96／2.89 ms（均按 Orthrus 验证调用折算）。现有输出和调用次数下，每次还需节省 10.44／9.87 ms 才追平原生 MTP3。即使消除恢复和剩余墙钟差额，起草和验证还需合计节省 8.48／6.97 ms。真实历史 head 的接受数为 2.26／2.24；受控结果用于同路径成本预算，不能用来报告未获得的 checkpoint 的真实吞吐。[同卡阶段预算](validation/pypto-qwen38/tp2-round6-20261201/matched-head-mtp3-budget.json)

将 Adam 更新和 BF16 执行视图生成合在一次参数读取中。真实 last-4 使用 step160、111 卡 7、512 上下文、物理 16 行，五个有效更新和一个无效输入的判定、梯度统计及最终 6.37 GB 状态逐位一致。排除首个冷步骤和无效更新后，四步优化器中位数从 109.25 降到 106.06 ms，整步从 184.12 降到 180.65 ms。当前数据使用本地发布探针。TP2 跨卡发布和整条请求用时另测。[四层实测原始数据](validation/pypto-qwen38/tp2-round6-20261201/adam-render-fusion-last4-ab.json)

GDN 输入投影融合 NZ 权重的整网对照在 61 卡 3/5、K8 七候选、512 上下文的同一组 12 条 GSM8K 完成。单／双请求 92 行抽查 draft 全词表 logits 逐位一致，序列与同卡 AR 一致。原版与融合吞吐分别为 36.01→35.98 和 62.44→61.69 tok/s。原台架的投影耗时优势在实际整网中未保留，因此继续采用原来的投影调度。[实机结果](validation/pypto-qwen38/tp2-round6-20261201/draft-gdn-qz-nz-serving-ab.json)

167 卡 0/1 的真实 27B 双卡验了紧凑 GDN 回滚分配。512 上下文、K32／31 候选，覆盖 4／8／16 行的 11 组单／双请求布局。166 行全词表 logits、16 份接受后 KV/GDN 状态和 16 行恢复后续写 logits 与逐 token 参考完全一致。16 行配置每 rank 只分配 2,478,833,664 字节快照，由 9.23 GiB 降到 2.31 GiB。台架仅加载原生目标权重用于隔离 verifier，未用来报告完整 Orthrus 服务的 HBM 或吞吐。[原始精度及显存数据](validation/pypto-qwen38/tp2-round6-20261201/compact-verifier-allocation-parity.json)

61 卡 6/7 在一个固定 K32／31 候选的真实 27B 进程内比较 8 行、16 行和自适应验证。512 上下文，12 条 GSM8K 各输出 64 token，每组逐 token 匹配同批大小 AR，采样及混合批的固定种子输出和 RNG 也一致。真实 head 平均接受 2.28／2.30 个时，8 行单／双为 32.49／52.39 tok/s，自适应为 32.79／50.58。约 4.5 个受控接受时，自适应 53.11／83.64，8 行 52.77／82.57，16 行 49.80／78.17。平均接受约 14.75／14.67 的受控流下，固定 16 行把单／双验证调用从 96／48 降到 48／24，吞吐由 99.34／156.73 提到 125.91／193.50。自适应为 119.87／179.96。当前发布保留 8 行策略。受控数据衡量验证宽度，真实 checkpoint 需要单独评估。[同进程完整形状和分段用时](validation/pypto-qwen38/tp2-round6-20261201/adaptive-verifier-width-ab.json)

逐行四行 verifier 在 61 卡 3/5 通过真实 last-4 在线回归。K8 三候选、313-token 输入，单请求 greedy、双请求混合 temperature=1/Top-K8。生成、采样 RNG、接受及回滚计数、5／11 次更新统计和两 rank 最终 head 哈希全部一致。验证累计用时由 3.384／4.447 秒降到 3.292／4.292 秒。首次 B2 使用的候选臂有约 3.08 秒额外起草时间，测试只预热了 B1，B2 的整体吞吐暂不能用于归因。[在线回归原始记录](validation/pypto-qwen38/tp2-round6-20261201/short-rowwise-last4-ab.json)

四行逐行归约另在 61 卡 6/7 跑了独立 KV/GDN 回滚探针，512 上下文、三候选。7 组实际单／双请求、跨页和不同拒绝位置的 37 行全词表验证 logits、10 份 KV/GDN 接受后状态、10 行续写 logits 均与逐 token AR 逐位一致。[回滚实测](validation/pypto-qwen38/tp2-round6-20261201/short-rowwise-state-parity.json)

在 Adam 与 BF16 渲染融合的基础上，把候选参数有限性和平方和的首级归约也移到同一次权重遍历，保持 4096 元素原归约分组。111 卡 7 使用相同 step160、真实 last-4、512 上下文和物理 16 行，五次更新与一次拒绝的梯度统计、最终 6.37 GB 状态逐位相同。比较四个预热后的有效步骤，优化器子阶段由 107.01 降到 102.34 ms，整步由 182.58 降到 178.12 ms。这组基线已经融合渲染，未计入 TP2 的实际发布。[实机时延和哈希](validation/pypto-qwen38/tp2-round6-20261201/adam-render-check-fusion-last4-ab.json)

逐行四行 verifier 的真实 last-1 在线在 61 卡 3/5 复验。与 last-4 相同的 313-token 提示、K8 三候选和单／双设置，5／11 次更新以及两 rank 最终 BF16 head、生成、采样 RNG 逐位相同。验证累计用时由 3.403／4.385 秒变为 3.257／4.244 秒。双请求候选作为该形状首次起草测量多花约 3.21 秒，与 last-4 测得的首次起草差额相近。分别预热每一臂的实际 B1/B2 形状后再比较在线端到端性能。[last-1 精度及分段时间](validation/pypto-qwen38/tp2-round6-20261201/short-rowwise-last1-ab.json)

异步 Orthrus 在 167 卡 2/3 跑过真实 last-4。K8 七候选、313-token 提示、单请求 greedy、双请求混合采样，生成、RNG、更新统计、两 rank 发布哈希与同步一致。异步分别排了 63／65 次后续批。B1 的中位 TPOT 41.90→40.02 ms。B2 的首次起草在异步臂额外花约 3.17 秒，该用例本来只预热单请求，需补齐 B2 预热再判断吞吐。[真实 TP2 异步回归](validation/pypto-qwen38/tp2-round6-20261201/orth-async-last4-ab.json)

61 卡 0/1 的 last-4 对照为每个性能臂预热相同的单／双请求形状并重置训练状态。K8 三候选、313-token 输入，完整在线用时的单／双吞吐从 20.11／21.08 提到 20.88／21.41 tok/s，验证累计时间减少 5.4%／3.4%，输出、RNG、更新和发布后的权重再次全等。四行逐行归约随部署提交 `00ef383` 启用。精度覆盖固定 head、温度 1、跨页回滚及 last-1/last-4，发布包 19 项 CPU 测试通过。[预热后在线结果](validation/pypto-qwen38/tp2-round6-20261201/short-rowwise-last4-warmed.json) · [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/00ef3830da3d9ad690a4392f94592d2137016be5)

167 同卡 last-1 异步回归也通过，64／66 次 lookahead，固定种子轨迹、各步更新统计及两 rank 发布权重全等。单请求同热度下持平，双请求异步臂的首次起草多 3.54 秒。异步仍需对每个 B2 性能臂预热后复测。[异步 last-1 细节](validation/pypto-qwen38/tp2-round6-20261201/orth-async-last1-ab.json)

61 卡 2/4 的独立设备追踪使用同一发布版、同样 51-token 前缀、相同模型和请求数。每次只执行一次真实 dispatch，采集后与独立正常执行逐 token 对齐。用实际编译的 kernel metadata 解释匿名函数编号，对每 rank 合并同时运行任务的时间段。最长的 Orthrus K8 起草调度在单／双请求分别约 39.8／42.2 ms，投影及 FFN 活跃约 27 ms，双向 Attention 约 0.45／1.11 ms。八行 verifier 主调度约 37.8／41.7 ms，原生 MTP3 四行主调度约 35.1／37.8 ms。MTP 的额外入口及所有方案的端到端吞吐另计。各类别可能重叠，profile 的主机墙钟包含采集开销，设备任务区间也不等于硬件带宽计数器。[设备区间数据](validation/pypto-qwen38/tp2-round6-20261201/matched-device-attribution.json)

167 卡 2/3 比较给 K8 起草的 64 层 FFN down 单独加载 NZ 权重。512 上下文、七候选、12 条 GSM8K 各输出 64 token，单／双抽查 112 行全词表 draft logits 逐位一致。单请求 23.05→23.37，双请求 41.90→42.11 tok/s，同时每 rank 多分配 5.31 GiB。保持共同 ND 权重。该节点的两个性能臂使用同一 head 文件，抽样校验显示该文件与 61 的历史 head 权重不同，两者的 manifest 文本相同，吞吐不跨节点合并。[实机及显存数据](validation/pypto-qwen38/tp2-round6-20261201/draft-nz-down-ab.json)

连续零接受后跳过一轮起草，在 61 卡 0/1、K8 五候选、512 上下文下完成。同一真实 head，关闭／单次／连续两次零接受的单／双吞吐分别为 35.89／62.70、35.47／60.35 和 36.44／62.87 tok/s。双次阈值各只触发两次，三次阈值未触发。全部 greedy 输出与 AR 逐 token 匹配，默认调度保留。[流量及分段详情](validation/pypto-qwen38/tp2-round6-20261201/zero-acceptance-fallback-ab.json)

61 卡 3/5 的起草 TP2 归约比较逐行同步、保留本 rank 的向量结果、每两行共用一次同步。FP32 两卡分片、物理 16×5120、128 个 epoch、8 套交替输入，9 个有效行布局的 BF16 输出与 CPU 舍入参考逐位一致，所有 credit 归零。每两行同步在这个台架节省 1.12%–7.58%（约 0.06–0.30 ms），单独保留本 rank 输入在另一组试验最多节省约 0.05 ms。两行同步候选已接入使用同一 resident head 的固定权重服务 A/B，验证 actual 与约 4.5 接受回放。当前是隔离归约数据。[三方案实机时间与形状](validation/pypto-qwen38/tp2-round6-20261201/draft-paired-credit-ab.json) · [候选代码](validation/pypto-qwen38/tp2-round6-20261201/prototype-paired-reduce.py)

早期四行 verifier 沿用了原生 MTP3 的输入、决策和状态快照布局。扩大为八行同时涉及连续候选的因果计算、分页 KV、48 层 GDN 拒绝回滚和在线教师信号。上线时按实际通过回归的形状逐步开放。当前 fork 版支持 512、1024、2048、4096 配置，固定 head 的 8K/16K 编译已过，端到端验证仍在排队。纯采样目前保持四行逻辑验证，以保留每次起草和接受判断的 RNG 消费顺序。

紧凑快照候选在 167 卡 0/1 通过原生 AR 与 MTP3 回归。相同 512 上下文、预填测试包含 跨越 128-token 分页边界的 129／130／131-token 输入，原生两个模式均保留 9,915,334,656 字节/rank 的原快照分配，单／双请求 greedy 序列和非计时计数一致。此结果隔离部署更改对原生路径的影响，Orthrus 自身的四／八行固定 head 正在同卡验证。[原生模式回归](validation/pypto-qwen38/tp2-round6-20261201/compact-native-regression-summary.json)

在 BF16 TP2 当前参数布局下，64 层共用 FFN 的 gate/up 和 down 矩阵是 17,112,760,320 字节/rank（15.9375 GiB）。原生 MTP 的同类矩阵为 267,386,880 字节/rank（0.249 GiB），多步调用复用这一套权重。这里统计的是唯一参数容量，运行时 HBM 字节和算子活跃时间需要分别实测。共享 resident 权重能节省装载和显存，Orthrus 起草仍会在这些层对 draft hidden 做前向。要进一步接近 MTP3，重点是更快地执行这轮前向和宽 verifier，或在多请求间把两个阶段的共同 FFN 权重读取合并进同一计算批。后者需要保持请求间独立的因果状态和拒绝回滚，属于待验证设计。

同一个真实 head 的两行起草 TP 同步整网 A/B 已完成。61 卡 3/5、K8 七候选、512 上下文、12 条 GSM8K 各 64 token。全部 greedy 输出、接受及回滚计数、抽查的完整 draft 词表一致。真实轨迹单／双从 35.96／61.91 到 35.93／61.69 tok/s。约 4.5 接受数的受控轨迹从 58.20／100.01 到 56.46／100.06 tok/s。独立归约台架的小幅省时未转化为稳定的端到端收益，保持原实现。[整网实测](validation/pypto-qwen38/tp2-round6-20261201/draft-paired-credit-serving-ab.json)

61 卡 2/4 的温度 1、Top-K8、同卡同模型对照完成。12 条 GSM8K 每条 64 token，AR 为 8.75／11.49 tok/s，K4 三候选为 17.54／20.76，K8 七候选为 15.44／20.87。K8 单／双接受数是 2.13／2.13，验证调用数从 K4 的 265／140 增至 283／159。K8 的采样继续按四行逻辑验证。每个模式的短预热复跑输出和 RNG 对自己的同种子参考一致。该发布版的原生融合 MTP3 仅支持 greedy，因此没有温度 1 的 MTP3 数字。[实测汇总](validation/pypto-qwen38/tp2-round6-20261201/tp2-temperature-one-summary.json)

四行 GDN 计算候选将短卷积和 Q/K 归一化合并，再把递推输出门控放在同一阶段。61 卡 0/1 真实模型的七组短块布局中，37 行完整词表 logits、10 组接受后 KV/GDN 状态与 10 行恢复后的续写 logits 和逐 token AR 逐位一致。完整服务的同卡吞吐门槛仍待结果。[状态精度回归](validation/pypto-qwen38/tp2-round6-20261201/short-gdn-epilogue-state-parity.json)

61 卡 0/1、真实 27B BF16、512 上下文、K4 三候选。同卡整网中，四行 GDN 融合的单／双请求为 34.47→35.01／62.19→63.06 tok/s，每次验证 44.42→43.16／49.82→48.50 ms；greedy、采样 RNG、完整词表抽查一致。同一候选已启动实际 last-1 和 last-4 的训练、发布和回滚复测。在独立 A/B 中，将四行 greedy 接受判定和回滚合入主模型验证调用，单／双从 33.32→34.10／61.38→62.02 tok/s，253／129 次验证和接受数保持一致，独立恢复平均用时从 1.19／1.34 ms 降为零。两项在不同进程单独比较，尚未测叠加收益。八行合并继续验证受控 4.5 接受和提前停止后的额外回滚。[GDN 整网](validation/pypto-qwen38/tp2-round6-20261201/short-gdn-epilogue-serving-ab.json) · [内联回滚](validation/pypto-qwen38/tp2-round6-20261201/inline-greedy-rollback-k4-serving-ab.json)

61 卡 3/5、512、K8 七候选的固定 head 温度 1 Top-K8，用一次八行验证保持两个逻辑四行块的 RNG 顺序。单请求／双请求／greedy 混合双请求的验证调用从 281／165／145 到 246／137／128，输出、RNG 及每轮计数全等。由于预计算最终未达位置的分布与候选，吞吐从 18.14／22.91／33.40 降到 16.12／19.40／30.10 tok/s，继续采用默认四行。后续候选仅在已备好输入或上一轮接受前缀足够长时提前验证。[固定种子 A/B](validation/pypto-qwen38/tp2-round6-20261201/wide-sampled-verifier-k8-ab.json)

同形状预热并重置训练和权重后的异步服务对照完成。真实 last-4 单／双请求为 20.02→20.00／20.91→20.69 tok/s。last-1 为 21.94→22.04／23.39→23.34 tok/s，last-1 双请求中位 TPOT 66.25→65.57 ms。生成、采样 RNG、更新与两 rank 发布哈希再次一致，现有请求形状下吞吐基本持平。[last-1](validation/pypto-qwen38/tp2-round6-20261201/orth-async-warmed-last1.json) · [last-4](validation/pypto-qwen38/tp2-round6-20261201/orth-async-warmed-last4.json)

167 卡 0/1 的紧凑快照完整 AR／MTP3／K4／K8 回归已结束。四臂均匹配同并发 AR，候选与现网计数一致。每 rank 快照 K4 节省 8.66 GiB、K8 节省 8.08 GiB。单／双整体 K4 22.21→22.76／39.14→40.03 tok/s、K8 21.74→21.85／39.31→38.23 tok/s，选项主要价值是容量。准备上仓的版本还将卷积快照地址显式展平，避免跨逻辑 bank 借位，继续按一／两个工作 slot 复验。[完整同卡报告](validation/pypto-qwen38/tp2-round6-20261201/compact-verifier-serve-ab.json)

111 卡 7 对 BF16 M16 的 draft FFN gate/up 加 SwiGLU 做独立 PipeUtilization 采样。这项探针每次执行 64 层同型投影，四组 resident 权重，160 次重复。21 个 Cube core 的 MTE2 中位数 77.8%（77.1%–78.3%），MAC 中位数 20.6%，MTE1 中位数 70.2%。优先检查权重搬运和执行重叠。该为独立测量的每核聚合，未用于推断整网 HBM 带宽或硬件上限。CANN 8.5.2 的 app 采集没有捕获分布式 worker 的记录；单设备系统采集成功，通过同版本的分析入口解析。[采样数据](validation/pypto-qwen38/tp2-round6-20261201/draft-ffn-pipe-utilization.json)

同卡完成起草侧 48 层 GDN 只读卷积和 Q/K 归一化的融合台架。使用非零历史，原 FP32 加法和 BF16 舍入顺序，各形状的 V、FP32 Q/K 全部逐位匹配。块行数 1×16、2×8、1×32、2×16、2×32 的一次单卡调用分别从 1.294、1.504、1.362、1.580、1.703 ms 降到 1.204、1.438、1.202、1.426、1.384 ms。真实服务候选已接好，排队比较同一 head 的 K8 真轨迹和接受数约 4.5 的回放。[设备数值和时延](validation/pypto-qwen38/tp2-round6-20261201/draft-conv-qk-isolated-ab.json)

四行 GDN 融合已在 fork 的 0705a2a 启用固定 head 路径，生产入口 19 项 CPU 回归通过。last-4 使用真实 27B、313-token 提示、K8 三候选和同形状预热后，单／双输出、采样 RNG、5／11 次更新、2／5 次发布和权重哈希继续逐位一致。整体吞吐分别是 20.20→19.46、21.02→20.86 tok/s，在线仍走已发布的逐行 verifier。两种执行模式各自使用通过吞吐门槛的路径。[last-4 对照](validation/pypto-qwen38/tp2-round6-20261201/short-gdn-epilogue-last4-warmed.json) · [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/0705a2a)

167 卡 2/3 的 fork 00ef383 完整宽度矩阵覆盖 512 上下文、12 条 GSM8K ×64 个输出 token、greedy、BF16 TP2。AR 单／双为 21.97／41.61，原生 MTP3 为 63.70／105.41 tok/s。此处真实 head 接受约 1.11 个，单／双实测最佳均为 K4 三候选，即等候选数基线 23.62／43.50 tok/s。K8 五候选的约 4.5 受控轨迹为 58.18／99.39 tok/s，按原调用数还差 8.30／6.12 ms 每次验证。全部输出与同并发 AR 一致。该 head 两 rank 的权重抽样哈希在各宽度一致，与 61 的历史 head 是不同权重。[完整同卡结果](validation/pypto-qwen38/tp2-round6-20261201/fork-00ef383-gsm8k-all-widths.json)

四候选的 K8 温度 1 优化在 61 卡 0/1 验证。四个候选提议后，额外的 verifier 输入已经具备，可以在同一次设备执行计算后续分布。仅在四项全接受且没有停止时才取后续样本。现有 K8/四候选、Top-K8、512、12×64 的逐 token 输出、RNG 和接受计数一致。单／双请求由 16.43→19.27、23.68→25.41 tok/s，混合双请求 33.13→33.71。可部署版省去提前采样，20 项 CPU 回归通过，实际服务复验待回收。[四候选同卡数据](validation/pypto-qwen38/tp2-round6-20261201/temperature-one-sampled-bonus4-ab.json)

8K K32 在第一个 4095/4097 页界和长提示上的单请求通过，双请求在一条 8015-token 提示上复现第 18 个输出分叉。真实 head 和受控回放均出现同一个现象，四行和八行验证也均复现。对照第 8031 个输入位置，目标 AR 的 token 2984 和 43089 同为 22.5，分块验证的后者为 22.625，完整词表最大差 0.125。已启动保留 AR 投影顺序、分别使用 AR 或逐行 TP 的隔离对照，8K/16K 保留在验收范围。[真实长上下文首分叉](validation/pypto-qwen38/tp2-round6-20261201/long-context-8k-first-diff.json)

八行内联恢复真实 head 的单／双请求吞吐从 35.91／62.18 到 36.78／62.66，约 4.5 接受的同路径回放从 58.63／100.90 到 59.32／102.06 tok/s。验证次数和接受计数相同。另触发了接受前缀中间的 stop token，确认退回更早快照后正确结束。在独立起草融合 A/B 中，读取历史卷积与 Q/K 归一化合并的实际轨迹吞吐 35.93→36.26、61.98→62.19，受控 58.39→58.47、100.14→100.51；完整词表抽查、输出与接受计数一致。两项分别衡量。[回滚](validation/pypto-qwen38/tp2-round6-20261201/inline-rollback-k8-ab.json) · [起草 GDN](validation/pypto-qwen38/tp2-round6-20261201/draft-conv-qk-serving-ab.json)

111 卡 7 的 M16 gate/up + SwiGLU 进一步实测 N64/128、K128/256/512、二级／三级软件流水和 64/68 个逻辑块。每候选四组权重、64 层、12 次交错。实际通过精度的最快仍是原配置 5.64 ms，最接近的变体 5.73／5.77 ms。N128/K512 的双缓冲变体编译 557,056 字节，超出 A2 的 524,288 字节矩阵缓冲限制。更大的节省取决于减少权重读取或在其他阶段复用已读数据。[tile 矩阵](validation/pypto-qwen38/tp2-round6-20261201/draft-ffn-panel-pipeline-ab.json)

真实 peer 发布下，last-4 将 Adam、BF16 执行权重生成、候选检查融合后，单／双平均训练步骤 136.46→124.73／136.49→127.04 ms，整体服务吞吐 20.28→20.52／21.59→21.79 tok/s。5／11 次更新、2／5 次发布及两 rank 最终权重和生成完全一致。last-1 相同策略的双请求吞吐 24.10→23.06 tok/s，因此发布候选只给 last-4 使用。113 项 CPU 回归通过，移除中间实验模式后正在用真实 peer 发布复验。[last-4](validation/pypto-qwen38/tp2-round6-20261201/adam-render-peer-last4-ab.json) · [last-1](validation/pypto-qwen38/tp2-round6-20261201/adam-render-peer-last1-ab.json)

last-4 Adam 融合的部署入口在 167 卡 0/1 双 A2 复验通过。512 上下文，K8 三候选，313-token 输入，同形状预热后单／双实跑 5／11 次训练与 2／5 次发布。输出、采样 RNG、每步损失和非计时训练统计、两个 rank 的最终 BF16 分片哈希均与先前逐位版一致。单次部署 smoke 吞吐分别为 21.19／20.82 tok/s。上段同进程原版对照用于估计改动收益。[部署回归](validation/pypto-qwen38/tp2-round6-20261201/adam-render-last4-production.json)

八行 GDN 卷积＋Q/K 归一化的整网同卡结果已回收。61 卡 3/5，真实 27B、固定全层 head、512 上下文、K8 七候选，真实 head B1/B2 为 35.73→35.56／61.82→60.19 tok/s，约 4.5 接受回放 56.55→58.07／99.77→100.61 tok/s。全部输出逐 token 匹配，真实请求未见增益，保持默认路径。8K 双请求另外确认四行、八行和切回原 AR 投影及归约的四组在同一行分叉，不能通过只改投影或归约解决。[八行融合](validation/pypto-qwen38/tp2-round6-20261201/wide-verifier-conv-qk-serving-ab.json) · [8K 投影对照](validation/pypto-qwen38/tp2-round6-20261201/long-context-8k-projection-control.json)

167 的 K8 五候选、约 4.5 接受回放按目标调用折算，单／双起草约 43.96／46.26 ms，验证约 49.18／57.67 ms，独立回滚约 0.54／1.03 ms。追回同场 MTP3 需要约 8.30／6.12 ms 每次验证。61 独立 trace 的双向 Attention 只有约 0.45／1.11 ms，投影、FFN 和 TP 通信才是主要起草窗口。两个节点、两组数据分别用于观测相对差值与定位设备计算。

四候选采样 bonus 的部署版在 61 同一对 A2 上通过实际服务复验，fork 2f245a7 已启用。512 级配置，K8 温度 1 Top-K8，12 条 GSM8K 各生成 64 token。单／双／混合双请求分别 18.74→18.86、23.41→24.46、33.42→34.49 tok/s。验证次数 288→246、162→127、143→126。所有输出、RNG 消费、提议与接受计数一致。4K 配置的跨页和 top-p 精度回归已排队。[部署实机报告](validation/pypto-qwen38/tp2-round6-20261201/temperature-one-sampled-bonus4-production.json) · [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/2f245a7)

61 卡 3/5 在 0705a2a 上对照起草卷积＋Q/K 融合和设备内 greedy 接受及回滚的叠加收益。真实 27B BF16、512、K8 七候选、12 条 GSM8K 各 64 token，真实 head B1/B2 为 35.19→36.30／60.99→62.52 tok/s，约 4.5 接受回放为 58.13→58.88／99.59→100.59。逐 token 匹配同并发 AR，候选和接受计数、42 行抽查的完整 BF16 draft logits 逐位相同。接受前缀内遇到结束 token 时，正确执行更早状态恢复并结束。新版发布候选保留温度 1 bonus 改动，并将设备内决策归并缩至实际该批可用的 verifier 行数，继续跑同卡回归。[组合 A/B](validation/pypto-qwen38/tp2-round6-20261201/k8-draft-and-rollback-integrated-ab.json)

61 卡 3/5 实测两 rank 的逐行归约，改为发送方把 FP32 分片直接推入接收方窗口，保留原 FP32 加法顺序、BF16 舍入点及双向 credit。16×5120、128 epochs、8 套独立 payload、九组实际单／双请求 padding，所有 BF16 输出逐位且 credit 归零。单请求 8 行 4.323→4.388 ms，满双请求 8+8 行 5.555→5.622 ms。只有 1 个有效行时略快，其余多数形状变慢，保持原有读取路径。[归约台架](validation/pypto-qwen38/tp2-round6-20261201/draft-tp-push-credit-ab.json)

K8 设备内归并贪心 token 并随 verifier packet 一起返回的单项 A/B 在 61 卡 0/1 通过。512 上下文、七候选、12×64 的固定 head 单／双为 36.07→36.70／61.40→61.93 tok/s，约 4.5 接受回放 59.62→59.94／101.88→102.40。验证次数、输出、接受和回滚计数相同，块内提前停止也用更早的状态恢复。实机 verifier 时间变化在 −0.29 至 +0.09 ms/调用内，墙钟改善幅度小，仍需验证与生产合并后的效果。[设备回传 A/B](validation/pypto-qwen38/tp2-round6-20261201/k8-inline-packed-readback-ab.json)

167 卡 0/1 的 4K 温度 1 采样回归覆盖 128–4,063-token 提示、Top-P 0.95、K8 四候选、32 个输出 token，以及 greedy/采样混合双请求。输出、RNG 和接受统计全部一致。共享 bonus 行前后验证次数都为 90／45／45。单／双／混合吞吐 5.84→5.81／6.92→6.53／9.53→9.51 tok/s。正在测试仅在近期完整接受或同批已选择宽校验时计算额外行。[4K 采样](validation/pypto-qwen38/tp2-round6-20261201/k8-sampled-bonus-4k-top-p.json)

111 卡 7 的 BF16 纯向量搬运实测，设备内 resident 输入和输出各 512 MiB，每次调用已含主机启动，以 48／64 个逻辑核、32／64／128 行 tile 扫描，耗时 1.493–1.611 ms，对应总读加写 667–719 GB/s。它是向量复制参照。FFN 的 Cube 路径仍以实际 HBM 读计数为准，不能把向量复制的观测上限代入 FFN 模型。[复制数据](validation/pypto-qwen38/tp2-round6-20261201/a2-bf16-vector-copy.json)

K8 生产路径已推 fork 8da2359。61 卡 3/5、512 上下文、七候选，固定 head 起草 GDN 卷积与 Q/K 归一化融合，greedy 接受和状态恢复在目标调用内完成。归并只处理该物理 batch 可用的 verifier 行，两个 rank 的提交边界汇总后仍会与主机核对。真实单／双 35.67→37.19／62.40→62.51 tok/s，约 4.5 接受回放 59.01→59.34／100.98→102.59 tok/s。输出、接受统计和 42 行抽查 BF16 draft logits 逐位匹配，接受块内提前停止正确执行旧的更早回滚。四候选 Top-K8 采样和 greedy/采样混合也验证了 RNG、tokens 与计数一致。CPU 20 项通过。设备端额外写归并 token 的候选仍单独评估。[部署验证](validation/pypto-qwen38/tp2-round6-20261201/k8-fused-production.json) · [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/8da2359)

8K 冻结状态校验使用归档两个 8,015-token 提示和同一提交前 token 序列。61 卡 2/4 的 13 组物理 bucket 1／4、实际单／双请求、q1/q4/q8 和快照 0／1／2，在同一 GDN/页状态第 8031 个位置逐位相同，两项接近的分数均为 22.625。末尾重新运行原始 q1 也相同，排除探针污染。此前线上分叉的 AR 分数为 22.5/22.5，形状对照说明仍需查此前调度形成的历史状态。同一真实请求触发前后状态的探针已运行，8K/16K 暂未进入部署配置。[冻结状态数值](validation/pypto-qwen38/tp2-round6-20261201/long-context-frozen-state-shapes.json)

8K 线上探针复现第二条请求第 18 个输出分叉。第一条请求的预填分块和结束时 GDN 哈希完全相同。第二条请求因首条请求生成进度不同，预填分块尾部从 AR 的 128、19 行变成 Orthrus 的 128、6 行，且新请求刚完成 prefill 时的卷积和递推状态哈希已不同。以同一轮真实缓存执行单行与原八行在所捕获候选块的第八行逐位相同；这组重放在两臂的候选 token 前缀不同，仅用于验证同状态局部计算。后续用相同 64 行预填边界重跑两个端到端请求，观察分叉是否消失。[实际调度踪迹](validation/pypto-qwen38/tp2-round6-20261201/long-context-live-prefill-state.json)

四候选采样采用最近接受结果选择是否计算 bonus。两种上下文的原路径、总是合并和自适应三臂的输出、RNG、提议和接受统计全部一致。61 的 512／Top-K8 混合双请求三路为 33.25／34.32／34.72 tok/s；纯采样双请求的自适应第一臂 draft 累计多约 10.4 s，已补一轮验证有效 B1 与 B2 形状都跑过的预热。167 的 4K／Top-P0.95 没有真实使用 bonus，自适应使单／双额外打包从 81／62 降至 12／10。保留当前部署策略直到预热回归结束。[512](validation/pypto-qwen38/tp2-round6-20261201/sampled-adaptive-bonus-512.json) · [4K](validation/pypto-qwen38/tp2-round6-20261201/sampled-adaptive-bonus-4k.json)

111 卡 7 的 BF16 M16 gate/up + SwiGLU 按真实 64 层权重容量分配 64 个 resident 物理 bank，共 11,408,506,880 B。单次覆盖 64 层，中位 9.048 ms，实际执行 1545 次。CANN 8.5.2 的 HBM 设备采样保留中间 2–10 s 共 400 个时间点，读速中位 1,244.5 GB/s，P10/P90 1,199.6／1,251.9 GB/s；写中位 9.74 GB/s。逻辑权重容量按设备调用换算为约 1,260.8 GB/s，与硬件观测接近，和只循环四个物理权重 bank 的 5.64 ms 台架区分。这说明该隔离工况确实在流式读权重，还需结合真实推理图判断能否靠更多计算/搬运重叠或跨请求复用节省时间。[硬件 HBM 分样本](validation/pypto-qwen38/tp2-round6-20261201/draft-ffn-64-distinct-hbm-counters.json)

### 真实调度下的 8K 预填与双请求

61 卡 2/4 上的两个 8,015-token 提示使用 8,192 上下文、K32、31 候选和最多八行的单次验证。预填上限设为 64 后，126 次预填相关目标调用的分组和各请求的卷积、递推状态摘要在 AR 和 Orthrus 间相同。两条请求各输出 48 token，逐 token 一致。原分叉附近以相同已提交前缀和相同 GDN/KV 状态比较真实 q1/q8，完整词表逐位一致。这组诊断读回设备状态，耗时只用于运行记录。后续需要覆盖请求长短不同、错峰进入时 decode 与 prefill 同批，以及更高上下文。部署仍使用现有上下文档位。[8K 相同分块实测](validation/pypto-qwen38/tp2-round6-20261201/8k-matched-prefill-boundaries.json)

61 卡 0/1 在 512、K8 四候选、温度 1 Top-K8 下补测每臂实际预热 B1/B2 的双请求。纯采样时总是合并 bonus／自适应／从不合并分别为 23.81／22.07／23.63 tok/s。greedy 混合采样时为 35.07／34.99／31.81。生成、随机数和接受统计相同。该短流中自适应错过了一些能减少目标调用的轮次，部署保留现有合并策略。[预热数据](validation/pypto-qwen38/tp2-round6-20261201/sampled-adaptive-bonus-warmed-b2.json)

167 的先前部署栈在同卡、512 上下文验证了 AR、MTP3、Orthrus K4/K8 的完整 greedy 输出。紧凑状态快照对原生两路分配无影响，为 Orthrus K4、K8 每 rank 分别节省 8.66、8.08 GiB。吞吐有小幅涨跌，后续部署验收按降低显存占用判断，并回归最新 K8 融合的固定和采样路径。[对照数据](validation/pypto-qwen38/tp2-round6-20261201/compact-state-model-ar-mtp-orth4-orth8.json)

### 共享 FFN 权重的无损压缩台架

从真实 Qwen3.8-27B 权重抽取 gate/up/down、GDN 和全 Attention 投影的 315 个 128×512 块。4 位局部指数码加独立符号、小数和稀疏例外，20,643,840 个 BF16 值还原原始位模式，抽样编码负载约低 25%。111 卡 7 进一步对真实 gate/up 片段的 8,192×2,048 形状执行设备解包，33,554,432→25,755,648 字节（−23.24%），逐位一致。设备权重驻留，12 次交错测量的 BF16 直接复制中位 0.695 ms，解包后写回完整 BF16 为 0.954 ms。现有结果排除了直接在两个计算之间插入此解包和写回。要减少主路径 HBM 读量，需要验证片上解包后直接消费的计算核。[真实权重抽样](validation/pypto-qwen38/tp2-round6-20261201/draft-bf16-weight-compression-sample.json) · [A2 计时](validation/pypto-qwen38/tp2-round6-20261201/draft-bf16-lossless-decode-a2.json)

同一张 A2、同一批权重和同一计时协议下，每 tile 打包 2／4／8 行，解包并写回耗时为 0.924／0.890／0.940 ms，对应组内 BF16 复制为 0.715／0.676／0.726 ms。三组全部逐位正确。四行摊薄了一部分矢量操作，仍需要省掉完整权重写回才有机会获得加速。[2 行](validation/pypto-qwen38/tp2-round6-20261201/111-lossless-group-2.json) · [4 行](validation/pypto-qwen38/tp2-round6-20261201/111-lossless-group-4.json) · [8 行](validation/pypto-qwen38/tp2-round6-20261201/111-lossless-group-8.json)

### K8 当前发布路径的吞吐差距

61 卡 3/5、TP2、512 上下文、同一 BF16 模型。12 条 GSM8K 各输出 64 token，全部模式与同并发的 AR 逐 token 一致。原生两路使用发布 SHA 8da2359 重跑，Orthrus 使用与 8da2359 相同的 K8 设备内恢复和起草融合，同样设置在另一个服务窗口计时。

| 并发 | AR tok/s | MTP3 tok/s | Orthrus K8/7 真 head tok/s | 受控约 4.5 接受 tok/s | 受控起草 ms/验证调用 | 受控目标验证 ms/调用 | 追平 MTP3 尚差 ms/调用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 22.00 | 64.58 | 37.19 | 59.34 | 42.73 | 49.52 | 7.61 |
| 2 | 41.34 | 108.43 | 62.51 | 102.59 | 44.88 | 57.34 | 5.60 |

真实外网 head 平均每轮接受 2.28。受控实验每轮依然运行真实起草，再替换提案得到 4.48／4.45 个接受，独立恢复调用为零。差距按相同输出量所耗墙钟时间的差值、除以 Orthrus 的 138／72 次目标调用统计。这里跨服务窗口计算预算，同一轮完整档位矩阵仍在跑。[预算及形状](validation/pypto-qwen38/tp2-round6-20261201/k8-8da2359-matched-budget.json) · [AR](validation/pypto-qwen38/tp2-round6-20261201/k8-8da2359-ar-reference.json) · [MTP3](validation/pypto-qwen38/tp2-round6-20261201/k8-8da2359-mtp3-reference.json)

单卡 A2 的精确压缩投影把解包和矩阵乘编进同一混合核。以 8 套独立 8,704×5,120 的模型 gate 权重轮转、16 个输入行、N32/K256 tile。每个 bank 的 FP32 输出逐位一致，32 次测量中位 0.904→1.191 ms。空闲 HBM 读约 0.044 GB/s，运算窗口内原版／候选的中位读 98.41／56.86 GB/s，按实际调用率折算约 85.2／65.7 MB/次。减少了约 23% 的实际读字节，但 A2 矢量解包和跨核交接带来更长的投影耗时。此结果针对已试混合核边界，现行模型继续用 BF16 投影。[A2 计时与精度](validation/pypto-qwen38/tp2-round6-20261201/draft-lossless-projection-eight-bank-a2-latency.json) · [硬件计数](validation/pypto-qwen38/tp2-round6-20261201/draft-lossless-projection-eight-bank-a2-hbm.json)

167 卡 0/1 的 last-4 反向将单反馈块梯度预清零从 1,819,787,264 B 移到 11,264 B 的对齐尾部。512、K8 三候选、313-token 输入，预热后单／双的每步预清零中位 2.82→1.15／2.75→1.05 ms。5／11 次真实更新、2／5 次双 rank 发布均通过，token、RNG、非计时训练记录和最终权重一致。单／双端到端 21.13→20.88／21.34→21.73 tok/s。可稳定减少这段启动时间，短流墙钟的符号随并发而变。last-1 同路径单独复验后再决定部署。[在线实测](validation/pypto-qwen38/tp2-round6-20261201/online-last4-gradient-padding-ab.json)

### Latest matched matrix and deployment checks

61 卡 3/5 的 8da2359 完整 TP2 矩阵，512 上下文、12 条 GSM8K 各输出 64，全部路径与同并发 AR 逐 token 相同。候选数相同的 K4/3 为 34.58／63.01 tok/s，真实 head 的最佳 K8/5 为 37.32／64.04，原生 MTP3 为 64.58／108.43。K8/5 的约 4.5 接受回放仍执行完整起草，为 60.66／103.44，较 MTP3 分别慢 6.08%／4.60%。这次全部臂来自同一轮矩阵。受控单／双起草为 42.16／44.74 ms、验证为 48.33／56.75 ms，其余墙钟为 1.25／1.63 ms，均按目标调用数摊销。保持输出数和调用数时，追平还需每次少 5.57／4.75 ms。三、五、七、十五和三十一候选的原始统计均保留。[完整矩阵](validation/pypto-qwen38/tp2-round6-20261201/tp2-8da2359-matched-widths.json)

61 卡 2/4 补测 100 和 7,999-token 两个提示。128-token 上限下错峰到达时，纯 AR 和 Orthrus 的第二条预填分别为 63 和 74 块，GDN 状态摘要不同，最终 greedy 输出一致。64-token 上限配合 128-token 总预算后，错峰、同时进批、串行以及单条 prefill 隔离四组均得到相同预填分块、末端 GDN 状态和输出。最新 8da2359 候选使用固定预填配置，同一对卡上的前三种调度再通过。8K 采样仍需合并验收。[分块干预](validation/pypto-qwen38/tp2-round6-20261201/8k-heterogeneous-prefill-scheduling.json) · [部署候选](validation/pypto-qwen38/tp2-round6-20261201/8k-fixed-prefill-deployment-candidate.json)

紧凑快照与 K8 生产融合合用，167 卡 2/3 的物理 q8 快照从 9.234 降至 1.154 GiB/rank。固定 head 的实际和受控接受单／双请求逐 token 匹配，抽查 42 行 BF16 draft logits 逐位一致，提前结束、温度 1 和混合采样的 RNG 一致。last-4 在线的三组流也与旧布局逐 token、逐步训练记录和完整教师摘要匹配。四行／八行切换保持发布 7／7／11 次。这里的 8.08 GiB/rank 是分配差值，吞吐按同卡矩阵计算。[固定 head](validation/pypto-qwen38/tp2-round6-20261201/compact-state-k8-8da2359-serving.json) · [在线 last-4](validation/pypto-qwen38/tp2-round6-20261201/compact-state-online-last4-q8.json)

单块反向只预清零对齐尾部在 last-1 也通过同卡实际更新和发布。167 卡 0/1，512、K8 三候选、313-token 输入。单／双的每步清零中位 1.41→0.90／1.35→0.94 ms，5／11 次更新、2／5 次发布，输出、随机数、各步训练值及最终两个 TP rank 的权重均一致。115 项 CPU 包含没有对齐尾部时跳过清零的用例。多块方向仍按原逻辑累加梯度。[last-1 实测](validation/pypto-qwen38/tp2-round6-20261201/online-last1-gradient-padding-ab.json)

8 个真 gate 权重 bank 的压缩混合核进一步扫描 N16／N64。K256 均保持 FP32 逐位。N16 原版／压缩中位为 1.017／1.419 ms，N64 为 0.855／1.225 ms。三档都观察到当前 A2 解包与交接耗时超过读流量的节约。[N16](validation/pypto-qwen38/tp2-round6-20261201/draft-lossless-projection-n16.json) · [N64](validation/pypto-qwen38/tp2-round6-20261201/draft-lossless-projection-n64.json)

固定 head 的 8K 预填边界完成发布，fork `be013f6`。61 卡 3/5，TP2，输入 4,995／8,015 token，K32 四／三十一候选。每条采样请求使用固定种子，温度 1，分别覆盖 Top-K8 和 Top-P 0.95，以及 greedy 与采样混批。四行与八行设置下，三组的全部输出、采样 RNG、提案及接受计数一致；前两组验证调用 11→9。实际预填上限 64、全局 token 预算 128，20 项 serving CPU 通过。 [8K 实测](validation/pypto-qwen38/tp2-round6-20261201/8k-fixed-prefill-sampling-q4-q8.json)

| 固定推理算子 | 输入与样本 | 基线 → 候选 | 数值 | 结论 |
| --- | --- | ---: | --- | --- |
| 八行 × 双请求目标验证的 FFN down | A2 卡 7、物理 M16、N5120、K8704、24 套模型权重，2.139 GB；N128/K512、两级流水，驻留计时 14 次 | 2.626 → 2.375 ms（−9.54%） | FP32 输出及 BF16 舍入逐位一致 | 双请求真实模型 A/B 运行中 |

[原始计时与配置](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-down-a2.json)

同卡合测完整 FFN（Gate/Up、SwiGLU 和 Down），20 套实际 checkpoint 权重，M16/H5120/I8704。原路径 4.642 ms。仅 Down 使用显式 Cube tile 为 4.509 ms（−2.86%），再合并 Gate/Up 权重 tile 为 4.500 ms（−3.05%）。复用起草 Gate/Up 或只调 Gate/Up 流水均无收益。七组 FP32 输出和 BF16 舍入逐位一致。优先用真实双请求验证测量仅改 Down 的效果。 [算子计时](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-ffn-a2.json)

61 卡 2/4，BF16、TP2、K8/七候选、q8 greedy、512 上下文，12 条 GSM8K 各输出 64 个 token。同进程对照只替换两个请求均满八行时的 FFN Down。真实 head 双请求的两次均值为 63.03→63.42 tok/s，平均每次 verifier 53.09→52.42ms。约 4.45 接受回放 102.69→103.24 tok/s，目标调用 57.26→56.59ms，其余配置、输出与接受统计一致。抽查四个满双批调用的 64 行全词表 logits 逐位一致，与单请求的对照波动分开记录。 [TP2 实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-down-tp2.json)

111 卡 7 的输出投影台架改为 64 套真实 rank0 权重，M16、N5120、K3072。以 N128/K512、20 个 Cube workers、三阶段流水为最快档，2.647→2.284ms（−13.69%），六档 FP32 与 BF16 舍入逐位相同。已启动单独的正向起草整机对照。 [投影实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-output-projection-a2.json)

TP2 的三／四请求分组原型复验完成。61 卡 3/5、K4 三候选、512、每请求 prefill cap 32。B3 分对独立验证／合批验证 46.75／58.82 tok/s，B4 为 62.10／78.58，同批 AR 53.98／78.14。两组各 12 请求每条 64 输出，与 AR 逐 token 一致。混合采样的两个固定种子、输出和所有接受统计一致。该原型采用旧的快照布局，发布前需叠加紧凑快照并回归宽验证和实际部署负载。 [原型实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-k4-batch-three-four-tp2.json)

61 卡 2/4 发布版固定 K8/7 的 FFN 下投影通过 21 项 CPU、真实单／双 greedy 和混合采样。真实单／双吞吐为 37.20／63.68，约 4.5 接受回放为 60.05／103.40 tok/s。正常走八行内联还原且同批有足够的 16 个有效行时使用该算子。已推送 fork `6a83e58`。 [发布复验](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-down-release-tp2.json)

167 采用另一份 hash 不同的 head，分别验证固定 K8/7 的草稿投影。Down 候选卡 0/1，实际单／双起草每调用 44.306→43.411／46.647→45.732ms，约 4.5 接受回放 43.434→43.278／46.260→46.398ms。GDN 与 Full Attention 输出投影候选卡 2/3，真实起草 45.888→45.640／48.408→48.131ms，受控起草 44.791→43.874／48.661→47.728ms。每组各 84 行 draft logits 全词表逐位一致，真实及受控输出和接受统计一致。两对卡绝对性能分开报告。合并版复用发布 verifier 的投影核，正在同一真实 head 上测试。 [FFN Down](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-draft-down-tp2.json) · [输出投影](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-draft-output-projection-tp2.json)

三／四请求原型叠加紧凑快照后，61 卡 3/5 实测 K8 七候选、四行 verifier、512。B3 独立／合批验证 45.75／55.96 tok/s，B4 为 56.98／71.68，同批 AR 52.86／76.91。全部 greedy token 对 AR 一致。混合两种生成时输出、两个固定采样种子和验证统计一致。当前原型只合批验证，起草仍每两请求执行一次整网。该原型暂留研究路径。 [紧凑快照 TP2 实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-batch-three-four-compact-tp2.json)

### 固定 head 的 K8 起草投影

61 卡 2/4、固定全层 head、TP2、BF16、K8 七候选、q8、512 上下文。12 条 GSM8K 每条生成 64 token。基线和候选均包含 `6a83e58` 的 verifier Down。两臂在同进程分别预热，与同并发 AR 逐 token 一致，接受、拒绝与调用数相同。84 行全词表起草 BF16 logits 逐位一致，混合 greedy 和 temperature=1 Top-K8 的输出和采样 RNG 一致。确认后默认启用，推送 `cc09b77`。

| 流量 | 单请求 tok/s | 双请求 tok/s | 起草 ms/目标调用，单／双 |
| --- | ---: | ---: | --- |
| 真 head | 37.17 → 37.54 | 63.95 → 64.57 | 42.252 → 41.546 ／ 44.879 → 44.076 |
| 约 4.5 接受回放 | 60.05 → 60.28 | 101.91 → 103.58 | 42.221 → 41.732 ／ 45.368 → 44.406 |

[逐请求与分段实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-tiled-draft-projections-tp2.json)

61 卡 2/4 以 `cc09b77` 为基线，固定 K8/7 单请求扩展逐行 TP 归约，在加残差后沿原精度及 40×128 归约顺序计算 post-attention RMSNorm。真 head 单请求起草 41.613→40.753 ms/调用，墙钟 37.44→37.45 tok/s。约 4.5 接受回放起草 41.702→40.063 ms/调用，墙钟 60.25→61.58 tok/s。全部 greedy 输出、接受统计、84 行抽查 logits 及混合采样 RNG 精确。该融合只用于一次起草一个请求的固定 K8，启用版本 `7c2d595`。 [单请求归约实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-draft-solo-post-norm-tp2.json)

### 同卡基线重跑

61 卡 3/5、`cc09b77`、TP2、BF16、greedy、512、12 条 GSM8K 各生成 64 token。三种服务的模型和数据哈希、卡数、TP、请求流及同并发的完整 token 均经核对。此矩阵包括三候选对比和 K8 五／七候选。后合入的单请求归约融合在上一个独立对照中核验。

| 路径 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: |
| AR | 22.24 | 42.18 |
| MTP3 | 67.17 | 110.33 |
| Orthrus K8 三候选 | 34.95 | 62.51 |
| Orthrus 真 head 最佳 | 37.58（五候选） | 64.74（七候选） |
| Orthrus K8 五候选，约 4.5 接受回放 | 60.87 | 104.09 |

真实 head 最佳档平均接受 2.26／2.28。回放继续执行完整起草，替换候选 ID 构造 4.48／4.45 接受，起草 41.71／44.17 ms、验证 48.26／56.52 ms。以相同输出量、相同目标调用数追平同卡 MTP3，还需每次省 8.58／5.80 ms。 [实测速率与预算](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-cc09b77-61-summary.json)

### 固定推理的验证归约与投影

61 卡 2/4，TP2、BF16、512 上下文、K8 七候选。把目标模型 FFN 后的逐行归约、残差及下一层输入 RMSNorm 合为一段。原用的 40×128 求和顺序及 BF16 舍入保留。12 条 GSM8K 各 64 个输出，真实 head 和约 4.5 接受回放均与 AR 逐 token 相同，96 行全词表 logits 逐位相同，混合采样 RNG 一致。单请求验证 ms/调用在真实／回放分别为 46.71→46.17、48.99→49.32，吞吐 38.01→38.36、61.54→60.66。双请求为 51.65→51.36、56.30→55.81，吞吐 65.05→65.17、104.56→105.11 tok/s。单请求收益因负载而异，候选暂未启用。 [整机对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-next-norm-tp2.json)

| A2 卡 7 台架 | 实际权重及物理形状 | 原版 → 候选 | 数值 |
| --- | --- | ---: | --- |
| GDN QKV/Z | 48 层 rank0 真实 BF16 权重，M16、N5120+3072、K5120，N128/K512、20 Cube workers、两级流水 | 起草 4.416 ms，验证 4.130 ms，候选 3.882 ms | 六档两路 BF16 全部逐位相同 |
| 验证 FFN Down | 24 层 rank0 真实 BF16 权重，M16、N5120、K8704，4／6／8／12／16 有效行，N128/K512、20 Cube workers、两级流水 | 6 行 2.543→2.329 ms，12 行 2.534→2.303 ms | FP32 逐位相同且填充行未写 |

两项整机试验已启动，台架耗时单独记录。 [GDN](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-gdn-input-cube-a2.json) · [部分行 Down](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-partial-down-a2.json)

61 卡 3/5，K8/7、q8、512，固定相同全层 head，在真实起草与验证同时接入台架最佳的 GDN QKV/Z 投影。真实吞吐单／双 37.41→35.72／63.58→62.12，受控约 4.5 接受 58.33→57.61／102.23→99.40。相反顺序测双请求时结果同向，真实及受控的起草、验证分段均增长。84 行 draft 和 96 行目标全词表 logits 逐位一致，输出、接受统计和采样 RNG 一致。整机保留发布版，另行采集同图设备时间线。 [整机结果](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-gdn-input-cube-tp2.json)

61 卡 2/4 的固定 K8 五候选实测验证部分行 FFN Down。TP2、BF16、512，12 条 GSM8K 各 64 token。真实 head 单／双每次验证 46.236→45.525／52.159→51.417 ms，受控约 4.5 接受 48.310→47.970／56.529→55.889 ms。真实吞吐 37.60→37.97／64.49→65.03，受控为 61.75→61.78／104.36→105.09 tok/s。每组全部生成 token 和接受统计一致，72 行有效目标全词表 logits 逐位相同，混合采样 RNG 一致。该候选正在与 B2 的验证归约融合一起做发布回归。 [整机对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-partial-down-tp2.json)

61 卡 3/5 用相同 51-token 前缀、B2 K8/7 q8 跑成对设备轨迹，逐 token 与无 profiler 的结果一致。对比完整验证窗口，rank 0／1 为 41.316→43.212／40.408→42.154 ms，与整机方向一致。按活动区间去重，只做投影的时间在起草阶段增约 1.45–1.49 ms、验证阶段增约 1.55–1.70 ms。两 rank 的空闲区间变化不足 0.06 ms。此采样定位到图内投影时段，未证明单个核或硬件资源的因果归因。 [设备区间](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-gdn-input-device-attribution.json)

部分行 Down 与双请求验证归约后的输入 RMSNorm 合用，61 卡 2/4、固定 K8 五／七候选完成部署配置的同卡正确性检查。八组 greedy 输出和接受统计一致，四组共 168 行 verifier 全词表 logits 与独立对照逐位一致，混合采样 RNG 一致。K8/5 的真 head 单／双 38.48／64.36 tok/s，受控 62.37／103.00。单独试验和合并试验的吞吐来自不同服务窗口，正在同一实例补测两处优化合用的边际代价。 [组合正确性对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-epilogue-release-tp2.json)

61 卡 2/4 的固定双请求、约 4.45 接受回放，在同图依次启用原版、部分行 Down、再叠加归约及 RMSNorm。K8/5 三组每次验证 56.535／55.695／55.755 ms。前一组第一次起草出现约 3.12 s 冷开销，其吞吐不用于比较；后两组为 105.34／105.33 tok/s。K8/7 原版／合并 104.60／104.71 tok/s，验证 56.355／56.240 ms。所有配置逐 token 和接受统计一致。发布候选保留部分行 Down，并维持验证归约原版。 [选择记录](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-epilogue-selection-tp2.json)

部分行 Down 发布版 `ba2167d` 已启用并推 fork。K8 固定 greedy 的 M16 verifier 只写有效行。21 项 CPU 通过，61 卡 2/4、固定 K8/5、512、12 条 GSM8K 各 64 token，真实与受控同 AR 逐 token 一致。72 行 verifier logits 全词表与独立对照逐位一致，接受统计和混合采样 RNG 一致。真实单／双吞吐 38.50／65.27，约 4.5 接受回放 62.68／105.31 tok/s。发布验证采用独立运行窗口，收益看同进程 A/B，不直接与历史 MTP3 绝对值作公平比较。 [发布验证](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-verifier-partial-release-tp2.json)

### 投影直接写入 TP2 窗口

61 卡 2/4 的台架将 Cube 投影的 FP32 输出直接写入跨卡窗口，省去一次中间写回显存及拷贝。每 rank 预先驻留 8 组独立权重，连续执行 128 段有数据依赖的投影、归约及 BF16 残差。矩阵形状 M16/N5120/K3072。四种方案的全部 BF16 中间结果与原版逐位一致，轮末同步信号计数归零。下表计时不包含主机上传。

| 每请求有效行 | 现行行同步 ms | 直接写及逐行就绪 ms | 按组就绪 ms | 按组就绪双槽 ms |
| --- | ---: | ---: | ---: | ---: |
| 8／0 | 7.812 | 7.620 | 7.634 | 7.655 |
| 4／0 | 7.180 | 7.061 | 7.103 | 7.115 |
| 8／8 | 8.744 | 8.577 | 8.731 | 8.759 |
| 5／7 | 8.095 | 7.942 | 8.007 | 8.051 |
| 4／4 | 7.647 | 7.494 | 7.497 | 7.487 |

逐轮独立槽方案每 rank 要 40 MiB，双槽为 0.625 MiB。双槽回收依赖相邻两段完全有序的残差链，跨到分支前向须重新验证。另一次独立台架同一直接写改法在单请求八行和混合五／七行退化，两轮未显示稳定可用收益。保留现行同步。 [对照首轮](validation/pypto-qwen38/tp2-round6-20261201/fixed-tp2-projection-direct-window-a2.json) · [行与组同步对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-tp2-projection-ring-a2.json)

### K8 起草的 Attention 输入准备

111 卡 7、BF16、512 上下文台架。每次运行 16 层分页 Attention，每 rank 12 个 query head、2 个 KV head、head dim 256。预先驻留随机 BF16 输入和分页历史。候选分别合并四次 padding，以及将 Q/K 归一化、RoPE 和 padding 合并并直接写入 Attention 布局。两种候选的全部 Attention 输出都与原版逐位一致，覆盖跨页和上下文末端。表中每个 `历史+块` 表示一条请求的历史 token 数与块内有效位置数，计时包含 Attention core，不含数据上传和投影。

| 请求形状 | 只合并 padding 原版 → 候选 ms | 归一化、RoPE 及 padding 原版 → 候选 ms |
| --- | ---: | ---: |
| 55+8 | 1.248 → 1.176 | 1.391 → 1.234 |
| 126+8 | 1.255 → 1.170 | 1.382 → 1.231 |
| 503+7 | 1.261 → 1.184 | 1.385 → 1.211 |
| 55+8／79+8 | 1.704 → 1.556 | 1.828 → 1.511 |
| 126+8／255+8 | 1.743 → 1.564 | 1.868 → 1.527 |
| 503+7／511+1 | 1.743 → 1.582 | 1.876 → 1.520 |

第二个候选进入同进程真模型对照。 [合并 padding](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-attention-staging-a2.json) · [合并 RoPE 与 padding](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-attention-rope-staging-a2.json)

### `ba2167d` 固定 head 同卡对照

61 卡 3/5，TP2、BF16、greedy、512 上下文。同一模型及 12 条 GSM8K 请求，每条固定输出 64 token，单／双请求各臂均完成 768 token 并与本组 AR 逐 token 一致。K8 单请求每轮只调用一次目标验证，所有 K8 臂均在验证内完成状态恢复。 [数据与耗时拆分](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-ba2167d-61-summary.json)

| 路径 | 单请求 tok/s | 双请求 tok/s | 平均接受数，单／双 |
| --- | ---: | ---: | ---: |
| AR | 22.52 | 42.64 | — |
| 原生 MTP3 | 66.51 | 110.26 | — |
| Orthrus K4 三候选 | 34.90 | 62.52 | 1.97／2.00 |
| Orthrus K8 三候选 | 36.14 | 63.80 | 1.97／2.00 |
| Orthrus K8 五候选 | 38.48 | 64.92 | 2.26／2.24 |
| Orthrus K8 七候选 | 38.45 | 65.05 | 2.28／2.28 |
| K8 五候选，约 4.5 接受回放 | 62.28 | 105.48 | 4.48／4.45 |
| K8 七候选，约 4.5 接受回放 | 61.88 | 104.61 | 4.48／4.45 |
| K8 七候选，约 5.3 接受回放 | 70.12 | 121.43 | 5.30／5.27 |
| K8 七候选，约 6 接受回放 | 76.80 | 132.36 | 6.00／5.96 |

回放实际运行起草，再用已知 AR 续写替换提案 token，用于测量不同接受长度下的计算路径。在约 4.5 接受且 K8 五候选时，起草单／双为 40.20／43.80 ms，目标验证为 47.72／55.70 ms，其余墙钟摊销为 1.44／1.63 ms。保持相同输出与验证调用数，追平 MTP3 还需少 5.69／4.38 ms 每次调用。约 5.3 接受的 K8 七候选回放超过 MTP3 5.43%／10.13%。真实外网 head 在本流实际只接受约 2.3，不能把回放结果归入该 head 的实际吞吐。 [AR](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-ba2167d-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-ba2167d-mtp3.json) · [K4](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-ba2167d-orth4.json) · [K8](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-ba2167d-orth8.json)

内网昨晚的 forward 镜像固定 `0ae5958`，短测已经是 K8 八行、27 次起草和 27 次目标验证。正式流报告的 K8 固定 head 为 59.55 tok/s，原生 MTP3 为 70.60 tok/s。内网脚本另提供 `inference`，启动时无学习器，固定 `95c5e4c`，使用相同数据和卡重新测三条路径。内网脚本已验证版本选择和 GSM8K／SPoC 两组命令拼装，内网训练 head 的新版吞吐需独立实测。 [内网评测入口](https://github.com/wangzili121/online-speculation/blob/d750af0/online-speculation/deploy/company-eval/README.md)

### K8 双请求前处理融合的整机对照

61 卡 2/4、TP2、BF16、512、K8 七候选，12 条 GSM8K 各生成 64 token。同进程切换起草图中的两路实现，合批时使用新的 16 行 Q/K 归一化和 RoPE、两个独立的八行有效输入。双请求的真实 head 每次起草 43.85→43.32 ms，吞吐 64.83→65.42 tok/s。约 4.45 接受回放的起草 43.87→43.57 ms，吞吐 104.67→104.85 tok/s。起草和吞吐幅度分开记录，结果来自一组成对测量。

两路的最终 greedy token、接受统计、84 行抽查的全词表 draft logits 和混合采样 RNG 一致。合批与单请求共用 16 行投影形状，两个物理八行输入进入这条融合。单请求控制组的吞吐波动为 −0.07 至 +0.04 tok/s。 [同进程数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-attention-rope-serving-tp2.json)

发布版 `95c5e4c` 在构图时为双请求固定 K8 选择融合。21 项 CPU 回归通过。61 卡 2/4 的发布图与对照图的 greedy 输出、接受统计及 84 行全词表 draft logits 一致，固定种子的混合采样重跑也一致。独立编译覆盖 K8／1024 和 K32／8192 的 draft 与回滚图，吞吐对比仍以上述同进程数据为准。 [发布验证](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-attention-rope-release-tp2.json) · [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/95c5e4c)

### 发布图中各段的设备时间

61 卡 2/4、同一 51-token 前缀、512 上下文、固定全层 head、K8 七候选。单／双请求各取一次完整设备窗口，双请求 verifier 两条都处理八行。采集前后生成与无 profiler 运行和 AR 一致。下表为 rank 0 的设备区间，区间内的 Cube/AIV 重叠去重。归约活跃时段包含跨 rank 等待，采样时 rank 0 的该时段高于 rank 1。 [两 rank 与各核的区间](validation/pypto-qwen38/tp2-round6-20261201/fixed-95c5e4c-device-attribution.json) · [采集校验](validation/pypto-qwen38/tp2-round6-20261201/fixed-95c5e4c-profile-check.json)

| 请求和阶段 | 完整设备窗口 ms | FFN gate/up 独占 ms | TP 归约独占 ms |
| --- | ---: | ---: | ---: |
| 单请求起草 | 40.53 | 12.28 | 8.65 |
| 单请求验证 | 40.73 | 11.66 | 5.66 |
| 双请求起草 | 42.25 | 12.32 | 7.94 |
| 双请求验证 | 42.34 | 11.77 | 5.20 |

111 卡 7 的两个算子对照使用设备驻留输入。48 次真实 BF16 权重投影以原生 M16/N5120、K8704 或 K3072 运行，分别给 1／4／6／8 个有效行做掩码加载与写回。有效 FP32 输出逐位一致。K8704 在八行由 4.188 降至 4.145 ms，K3072 为 1.961→1.964 ms，端到端暂不采用。M8 原型被当前编译器的 Acc 与 Fixpipe 校验拒绝。128 次 RMSNorm 使用真实 gamma 和 `[16,5120]` 输入，10,485,760 个 BF16 元素逐位一致，逐行并行由 0.773 增至 1.071 ms，保留当前整 tile 调度。 [FFN Down](validation/pypto-qwen38/tp2-round6-20261201/fixed-draft-active-projection-8704-a2.json) · [GDN 输出投影](validation/pypto-qwen38/tp2-round6-20261201/fixed-draft-active-projection-3072-a2.json) · [RMSNorm](validation/pypto-qwen38/tp2-round6-20261201/fixed-draft-parallel-rms-a2.json)

61 卡 0/1 的 TP2 台架让每个有效行按 1／2／4 个宽度分片收发，各分片沿原 rank 顺序累加、按原 BF16 边界加残差。测试连续 128 次 M16/N5120/K3072 投影与归约，每 rank 8 套设备驻留的随机权重。五种单／双有效行形状的中间 BF16 结果全部逐位一致，最后同步计数归零。单请求八行为 7.909／8.081／8.630 ms，双请求 8+8 为 8.770／9.136／9.341 ms。五种形状均以一行一个归约任务最快，按列增加任务和握手无收益。 [驻留测试数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-tp-feature-stripes-a2.json)

### 固定 K8 的默认验证宽度

默认配置此前使用四行目标验证，K8 的七个候选可能触发第二次目标模型前向。`a323a7a` 的启动入口为固定 head K8 的四至七个候选自动选择八行，仍支持显式配置。22 项 CPU 回归通过，包含原生 MTP、固定头、在线头和显式四／八行配置。 [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/a323a7a)

61 卡 3/5、TP2、BF16、1024 上下文、128-token prefill 上限、256-token 批预算。K8 七候选，12 条 GSM8K 各生成 128 token，同一真实服务先后采用四行和八行上限，greedy 输出与同并发 AR 逐 token 一致，两种验证宽度的接受数相同。混合 temperature 0／1（Top-K8）在两路间输出和 RNG 一致。四行计时使用相同的已编译服务，比较验证计算和调度耗时，不包含启动显存与编译开销。 [原始结果](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-auto-verifier-1k-tp2.json)

| 工作负载 | 四行 → 八行 tok/s | 验证调用数 | 平均接受数 |
| --- | ---: | ---: | ---: |
| 单请求，真实 head | 38.52 → 41.36 | 544 → 436 | 2.486 |
| 双请求，真实 head | 61.63 → 70.62 | 324 → 232 | 2.486 |
| 单请求，受控回放 | 46.96 → 65.78 | 528 → 264 | 4.727 |
| 双请求，受控回放 | 81.14 → 111.12 | 276 → 138 | 4.727 |

受控组仍完成真实起草，替换候选 ID 用于匹配接受长度。内网现有 `inference` 入口已经显式使用八行，此组收益以原本走四行的配置为基线。

### 固定 K8 的 FFN 与 GDN 调度对照

111 卡 7，使用 `a323a7a` 的 A2 编译器和算子。FFN 的 32 套真实 BF16 TP 权重依次执行 Gate/Up 和 SwiGLU，每层结果重新归一化后送入下一层，物理 M16、H5120、I8704。GDN 输入包含 48 层非零 FP32 初态、24 个 value head、head dim 128、16 个物理行。每组记录驻留输入下交错执行的中位数，GDN 检查有效 BF16 输出、FP32 最终状态和所有有效回滚快照。GDN 输入按模型形状构造。

| 改动 | 单／双有效行 | 基线 → 候选 ms | 精度 |
| --- | --- | --- | --- |
| FFN Gate/Up 的连续 panel 分配，64 核步进改为 40 个连续任务组 | M16 | 7.618 → 7.562 | BF16 逐位一致 |
| GDN 预取 beta 和 decay | 8／8+8 | 3.111 → 3.189／4.571 → 4.693 | BF16 输出、FP32 状态和快照逐位一致 |
| GDN 单请求两半状态分核 | 5、7、8 | 2.605 → 2.510、2.841 → 2.839、3.019 → 2.977 | 同上 |
| GDN 偶数前缀仅保存一次更新的 FP32 输入，回滚时重算 | 8／8+8 | 3.005 → 3.165／4.461 → 4.746 | BF16 输出、FP32 最终状态和各前缀恢复结果逐位一致 |
| GDN 用向量广播替换乘以一的广播 | 8／8+8 | 3.113 → 4.093／4.480 → 6.442 | BF16 输出、FP32 状态和快照逐位一致 |

交错快照的两步前缀回滚 8+8 也由 0.934 增至 0.974 ms。单请求分核和 FFN 分工的绝对差值很小，发布图维持当前调度。 [Gate/Up](validation/pypto-qwen38/tp2-round6-20261201/fixed-gate-worker-sweep-a2.json) · [参数预取](validation/pypto-qwen38/tp2-round6-20261201/fixed-verifier-gdn-parameter-cache-a2.json) · [两半分核](validation/pypto-qwen38/tp2-round6-20261201/fixed-verifier-gdn-value-halves-a2.json) · [交错快照](validation/pypto-qwen38/tp2-round6-20261201/fixed-verifier-gdn-alternate-snapshots-a2.json) · [广播](validation/pypto-qwen38/tp2-round6-20261201/fixed-verifier-gdn-delta-broadcast-a2.json)

### 固定 head 的 greedy 选词

111 卡 7，以本地词表 124,160 和 BF16 logits 比较逐行选词、原生八行批量版以及保留稀疏扫描的向量归并候选。12 组含两个 TP shard 编号、无效行、跨 1,024 词分块的并列、带符号零、NaN/Inf；每项 FP32 决策包逐位一致。以下为 18 次驻留输入样本的中位数。 [完整对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-selection-a2.json)

| 物理行／有效行 | 逐行 ms | 批量 ms | 逐行扫描＋向量归并 ms |
| --- | ---: | ---: | ---: |
| 8／7 | 0.836 | 0.765 | 0.806 |
| 16／13 | 0.945 | 0.855 | 0.913 |
| 16／16 | 0.985 | 0.861 | 0.958 |
| 16／2 | 0.791 | 0.852 | 0.769 |

服务候选只在 K8 固定 head 的双请求起草及高有效行数的 greedy 八行验证使用现有批量入口。基准同时确认稀疏尾部要保留逐行选择。带采样的请求沿用原有实现。候选需完成真实 27B 同进程计时及混合采样回归后再决定是否发布。

167 卡 4/5、真实 27B BF16、TP2、512 上下文、K8 七候选。同一实例交替对照既有选词和按有效行数启用原生批量选词。12 条 GSM8K 每条生成 64 token，全部逐 token 匹配 AR。单／双请求抽查共 84 行起草全词表 logits 逐位相同，四组接受数一致，混合 temperature 0／1（Top-K8）的输出与 RNG 一致。真实 head 的平均接受约 1.10，回放组仍执行真实起草，再替换候选至约 4.45。 [实机原始数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-selection-serving-tp2.json) · [汇总](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-selection-serving-summary.json)

| 请求及接受来源 | 逐行 → 批量 tok/s | 每次验证 ms | 每次起草 ms（按目标调用摊销） |
| --- | ---: | ---: | ---: |
| 单请求，真实 head | 24.00 → 23.72 | 46.08 → 46.91 | 41.82 → 41.95 |
| 双请求，真实 head | 42.91 → 42.78 | 51.19 → 51.24 | 45.70 → 45.91 |
| 单请求，约 4.48 接受回放 | 57.71 → 57.99 | 51.10 → 51.36 | 42.70 → 42.28 |
| 双请求，约 4.45 接受回放 | 100.31 → 99.85 | 58.33 → 58.96 | 45.48 → 45.37 |

批量版的独立选词收益没有转化为稳定吞吐增益。保留逐行路径。

61 卡 5 另测 GDN value 维度切分，48 层、16 物理行、head dim 128，非零 FP32 初始状态。经 12 次驻留交错取中位，value tile 64→32 时单请求八行 2.992→3.455 ms，双请求 8+8 行 4.703→5.638 ms，另外三个混合行数组也同向。BF16 输出、FP32 最终状态和每个快照全部逐位一致。128 列候选的编译器 Vec 预算估算为 350,208 B，超过该目标允许的 188,416 B。64 列继续用于发布。 [原始记录](validation/pypto-qwen38/tp2-round6-20261201/fixed-verifier-gdn-state-tile-a2.json)

### `a323a7a` 的 512 上下文三路对照

167 卡 4/5、BF16、TP2、greedy、512 总上下文，预填上限和批 token 预算均为 128。AR、原生 MTP3、固定 Orthrus K8 七候选共享模型配置和 12 条 GSM8K，每条固定生成 64 token。AR 和 MTP3 独立启动，Orthrus 采用前述 A/B 的发布路径。三路所有生成 token 一致。Orthrus 的回放先运行完整草稿，再替换候选，平均每轮接受单／双 4.478／4.449。 [AR](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-167-512-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-167-512-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-selection-serving-tp2.json) · [汇总](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-167-512-summary.json)

| 路径 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: |
| AR | 20.44 | 39.23 |
| 原生 MTP3 | 62.41 | 101.88 |
| Orthrus，外网 head 实际约 1.10 接受 | 24.00 | 42.91 |
| Orthrus，约 4.5 接受回放 | 57.71 | 100.31 |

约 4.5 接受时，单／双请求分别落后 MTP3 7.53%／1.55%。固定输出及目标调用数，追平需每次目标调用少 7.26／1.64 ms。回放的起草和验证分别为 42.70＋51.10 ms／45.48＋58.33 ms，剩余墙钟摊销 2.64／2.53 ms。61 卡 3/5 的 1024 三路实验在其他作业入场后结束，保留已完成 AR 和已有四行／八行对照。此表采用完整的 167 三路数据。

### K8 候选数与接受长度

在同一对 167 A2 卡 4/5 续跑 `a323a7a`，沿用同一份 head、TP2、BF16、512 上下文、128-token 预填/批预算和每条 64 token 的 12 条 GSM8K。验证每行的测量序列均与相同并发度的 AR 逐 token 一致。AR 和 MTP3 沿用上节同卡实测，四档 Orthrus 在同一生存期内完成。K8 三候选使用四行 verifier，其他档位启用八行。 [数据与权重指纹](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-167-512-orth8-widths.json) · [按次验证的分段时间](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-167-512-width-summary.json)

| 候选数 | 实际约 1.1 接受，单／双 tok/s | 约 4.5 接受回放，单／双 tok/s | 约 5.3 接受回放，单／双 tok/s |
| --- | ---: | ---: | ---: |
| 原生 MTP3，三候选 | 62.41／101.88 | — | — |
| Orthrus K8，三候选 | 24.56／44.43 | — | — |
| Orthrus K8，五候选 | 24.30／43.23 | 59.95／100.69 | — |
| Orthrus K8，六候选 | 24.04／42.59 | 59.54／99.47 | 67.56／116.06 |
| Orthrus K8，七候选 | 23.88／42.72 | 59.11／100.63 | 67.25／116.18 |

真 head 的平均接受数在各档都约为 1.1，三候选吞吐最高。约 4.5 接受回放中，收窄到五候选后，单／双请求追平 MTP3 还需每次目标调用节省 3.66／1.24 ms。双请求五／七候选仅差 0.06 tok/s。约 5.3 接受回放的单／双最快为 67.56／116.18 tok/s，对应六／七候选，高于 MTP3 8.25%／14.03%；六、七候选的双请求相差约 0.1%。回放运行真实起草，再以已知 AR 续写替换候选，反映相应接受水平的推理成本。

### 固定 K8 起草的 FFN Gate/Up 软件流水

111 卡 7，32 套实际 BF16 TP 权重，M16/H5120/I8704，使用真实 gamma 和逐层输出依赖。现有、只对 Gate/Up 启用权重直读、使用 16 或 20 个计算组的显式双槽 Cube/Vector 流水，12 次交错样本中位数分别为 7.647、7.452、7.568、7.605 ms。四路有效 BF16 输出逐位一致。直读单项下降 2.55%，真实服务 A/B 同时覆盖七候选真 head 和五／七候选受控回放；服务效果以整机数据为准。 [真实权重台架](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-gate-software-pipeline-a2.json)

### 固定 K8 起草的 FFN 权重直读发布版

固定 K8 的 M16 起草在 Gate/Up 权重加载时使用已有的 L2 bypass。两个入口共用同一矩阵分块和 SwiGLU，沿用原有 BF16 舍入。111 卡 7 的 32 层真实权重串联，原图／公共实现缓存版／公共实现直读版分别为 7.718／7.644／7.444 ms，BF16 逐位一致。AIC 产物只给权重的两路读取生成 L2 bypass。通用缓存版的 AIC/AIV 操作序列与原图相同。 [单卡数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-streaming-release-a2.json)

167 A2 卡 4/5 在同一 27B 服务中编译缓存与直读两个程序，固定 BF16 head、TP2、512 上下文，12 条 GSM8K 各生成 64 token。表内每行的完整输出与匹配并发的 AR 一致，两程序的接受数、验证次数、84 行完整 BF16 draft logits 及混合 temperature 0／1（Top-K8）输出和 RNG 相同。 [部署 A/B](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-streaming-release-tp2.json) · [分段时间](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-streaming-release-summary.json)

| 请求与候选设置 | 缓存 → 直读 tok/s | 每次目标调用的起草时间 ms |
| --- | ---: | ---: |
| 单请求，真 head，七候选 | 24.42 → 24.50 | 41.16 → 40.78 |
| 双请求，真 head，七候选 | 43.44 → 43.75 | 45.03 → 44.41 |
| 单请求，约 4.48 接受回放，七候选 | 59.95 → 59.97 | 41.16 → 41.36 |
| 双请求，约 4.45 接受回放，七候选 | 102.30 → 102.41 | 44.63 → 44.43 |
| 双请求，约 4.45 接受回放，五候选 | 102.46 → 102.65 | 44.80 → 44.63 |

同卡既有 MTP3 双请求为 101.88 tok/s。回放的 A/B 提升较小，独立服务窗口的波动足以影响绝对胜负。动态原型的双请求真 head 43.07→43.79，约 4.45 接受、五／七候选分别为 102.06→102.91／101.46→102.62。部署比较采用编译时选择策略。22 项 CPU 测试通过，1K 与 8K 的固定 K8 起草/回滚四个程序分别编译通过。 [动态原型](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-streaming-prototype-tp2.json) · [原型汇总](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-streaming-prototype-summary.json) · [从 a323a7a 应用的制品补丁](../patches/pypto_qwen38_a2_tp2/fixed_k8_ffn_weight_streaming.patch) · [部署文件校验](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-streaming-release.sha256)

部署代码提交为 `1a2e8f2`。 [Qwen3.8-27B 部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/1a2e8f2be2996ea7a80efbc74d646560ff35c294)

### 固定 K8 单请求的八行 FFN

167 卡 4，TP2 rank0 的真实 BF16 权重，20 层 Gate/Up、SwiGLU、Down 串联。投影形状 M16／H5120／I8704，前八行有效，层间保留 BF16 转换与 checkpoint RMSNorm。各臂 14 次成对计时，有效行 FP32 和 BF16 输出均逐位一致。

| 执行方式 | 中位数 ms |
| --- | ---: |
| 发布图的权重直读和全行计算 | 6.930 |
| 现有有效行 Gate/Up 和 Down | 6.843 |
| 权重直读、八行 SwiGLU 和 Down | 6.756 |
| 保留缓存、八行 SwiGLU 和 Down | 7.303 |
| 只缩短 Down 有效行 | 7.118 |

最快臂保留 M16 Cube，缩短后处理和下投影输入，台架时长降 2.51%。第二步在真实 TP2 服务中与单请求 Attention 输出直连做同进程对照，共享相同 checkpoint、接受长度和目标验证路径。 [FFN 原始样本](validation/pypto-qwen38/tp2-round6-20261201/fixed-solo-eight-row-ffn-a2.json)

167 卡 4/5 的真实 TP2 A/B，BF16、K8 七候选、512 上下文、12×64 GSM8K greedy。候选仅改变单请求起草图中的 Attention 输出和八行 FFN，双并发请求执行到单请求尾段时也会进入此图。完整输出、接受统计、84 行全词表 BF16 logits 及混合采样 RNG 一致，22 项 CPU 回归、8K 的 K8／K32 编译通过。

| 请求与候选设置 | 起草 ms／目标调用 | 端到端 tok/s |
| --- | ---: | ---: |
| 单请求，真实 head，平均接受 1.10 | 41.820 → 40.912 | 23.83 → 24.29 |
| 单请求，约 4.48 接受回放 | 40.912 → 40.661 | 60.20 → 59.86 |
| 双请求，真实 head，平均接受 1.10 | 46.331 → 44.607 | 41.98 → 43.52 |
| 双请求，约 4.45 接受回放 | 45.605 → 44.451 | 99.78 → 101.18 |

单请求的两组起草均变短。高接受回放中，目标验证时间波动约 +0.65 ms／调用，大于起草省下的 0.25 ms，端到端暂未显示稳定收益。暂留研究候选。 [TP2 对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-solo-draft-ffn-attention-tp2.json)

### 固定 K8 的 GDN 衰减参数准备

111 卡 7，rank0 的 48 层真实权重，BF16，M16/H5120，每路仅计算前 32 列（实际 24 个 value head，其余为零）。对比两次原本的 128 列投影、复用基模的窄投影，以及把两路窄投影与 decay/beta 计算放进同一混合核。保留投影的 BF16 舍入、FP32 decay 和原始 beta 表达式，两个输出所有元素逐位一致。中位数分别为 0.989／0.913／0.860 ms。收益为每 48 层约 0.129 ms，整机是否受益待测。 [原始样本](validation/pypto-qwen38/tp2-round6-20261201/fixed-gdn-decay-projection-a2.json)

真实 27B 复测为 167 卡 4/5、TP2、BF16、512、K8 七候选、12×64 GSM8K。两臂的 greedy 输出、接受统计、84 行 draft 全词表 BF16 logits 和混合采样 RNG 均一致。表中时间按每次目标调用摊销。

| 请求与候选设置 | 起草 ms | 端到端 tok/s |
| --- | ---: | ---: |
| 单请求，真实 head | 40.823 → 40.652 | 24.42 → 24.51 |
| 单请求，约 4.48 接受回放 | 40.823 → 40.554 | 60.16 → 60.42 |
| 双请求，真实 head | 44.641 → 45.443 | 43.65 → 42.90 |
| 双请求，约 4.45 接受回放，七候选 | 46.107 → 44.601 | 99.63 → 101.42 |
| 双请求，约 4.45 接受回放，五候选 | 45.013 → 45.689 | 101.88 → 100.37 |

双请求收益随候选数和请求流变化。融合候选保持在研究侧。 [真实服务原始记录](validation/pypto-qwen38/tp2-round6-20261201/fixed-gdn-decay-projection-tp2.json)

### 发布版固定 head 的 1K 同卡对照

61 卡 3/5、发布版 `1a2e8f2`、TP2、BF16、1024 总上下文、128-token 预填上限、256-token 批预算。三路使用同一底模和 12 条 GSM8K 请求，输入为 38–124 token，每条固定生成 128 token。单／双各臂共 1536 token，所有 greedy 序列均与对应并发的 AR 逐 token 一致。

| 路径 | 平均接受数，单／双 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: | ---: |
| AR | — | 22.53 | 43.03 |
| 原生 MTP3，三候选 | — | 72.82 | 123.71 |
| Orthrus K8 三候选，真实 head | 2.085／2.085 | 37.50 | 66.25 |
| Orthrus K8 五候选，真实 head | 2.443／2.443 | 41.22 | 70.90 |
| Orthrus K8 七候选，真实 head | 2.486／2.486 | 41.62 | 70.79 |
| Orthrus K8 五候选，受控回放 | 4.727／4.727 | 67.04 | 113.97 |
| Orthrus K8 七候选，受控回放 | 4.727／4.727 | 65.99 | 112.73 |
| Orthrus K8 七候选，受控回放 | 5.350／5.350 | 73.84 | 130.17 |

回放仍完整运行 draft，替换候选 token 来控制接受位置。4.727 接受时，五候选每次目标调用的起草为 39.68／43.05 ms，验证为 45.85／53.10 ms，其余墙钟为 1.26／1.51 ms。保持输出与调用次数追平本轮 MTP3，单／双每次调用分别需再省 6.89／7.69 ms。七候选回放达到 5.350 接受时超过 MTP3 1.40%／5.22%。不同版本的吞吐比较需要同等请求和权重，回放数据用于估算计算预算。 [矩阵](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-1k-matched-summary.json)

### M16 FFN 下投影的列分块

111 卡 7、24 层真实 rank0 BF16 权重，M16/H5120/I8704、同一 ND 权重布局和 FP32 累加。20 个 Cube 组保持不变，比较输出列宽和 K 分块。全行时，N128/K512 两级预取为 2.481 ms，N128/K256 两级预取 2.468 ms，N256/K256 两级预取 2.415 ms，N256/K512 无预取 2.707 ms。四组输出逐位相同。

按 1／4／6／8／12／14／16 个有效行另测 N256/K256。有效 FP32 输出逐位一致，目标缓冲区的无效行保留哨兵值。七档中位数均下降 1.36%–2.33%，覆盖单请求、双请求尾部和满批。进入固定 K8 起草的真实服务对照。 [全行数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-down-wide-columns-a2.json) · [有效行数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-down-wide-columns-partial-a2.json)

167 卡 4/5 的真实 27B A/B 只更换固定 K8 起草的 FFN 下投影。TP2、BF16、512、12×64 GSM8K，逐 token greedy、接受统计、84 行全词表 draft logits 和混合采样 RNG 一致。

| 请求与候选设置 | 起草 ms／目标调用 | 端到端 tok/s |
| --- | ---: | ---: |
| 单请求，真实 head | 42.134 → 42.699 | 23.70 → 23.47 |
| 单请求，约 4.48 接受回放 | 41.888 → 42.787 | 58.37 → 57.92 |
| 双请求，真实 head | 47.427 → 47.133 | 41.95 → 42.13 |
| 双请求，约 4.45 接受回放，七候选 | 47.447 → 47.256 | 98.23 → 97.55 |
| 双请求，约 4.45 接受回放，五候选 | 46.754 → 45.910 | 98.46 → 99.32 |

宽列分块在单请求路径退化，又没有在两档双请求回放里同时提升整机吞吐，部署保留原分块。 [真实服务原始记录](validation/pypto-qwen38/tp2-round6-20261201/fixed-ffn-down-wide-columns-tp2.json)

### 起草词表投影与 greedy 选词

111 卡 7，真实 rank0 BF16 权重，M16/H5120、本地词表 124160。以相同的十个 K512 分块完成投影，对投影 BF16 结果直接算每块局部最优，再合并每行候选。测试包含正常行、全零并列、NaN 和无效行。所有 rank 局部决策记录逐位一致，保留全量 logits 的版本也逐位匹配原投影。

| 有效行 | 投影和选词分开 ms | 融合且保留 logits ms | 融合只输出决策 ms |
| ---: | ---: | ---: | ---: |
| 1 | 2.190 | 2.112 | 2.105 |
| 7 | 2.216 | 2.050 | 2.038 |
| 8 | 2.267 | 2.106 | 2.095 |
| 16 | 2.323 | 2.063 | 2.047 |

保留 logits 的融合候选进入真实服务，对比固定 K8 的单／双请求。该图把决策放在起草程序内，采样请求仍能读取 BF16 logits，纯采样走原投影。 [A2 原始样本](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-lm-head-a2.json)

61 卡 4/5 的固定 K8 同进程 A/B，BF16、TP2、512 上下文，12 条 GSM8K 各生成 64 token。全部 greedy 输出与 AR 一致，84 行全词表 draft logits、接受统计、混合 greedy/temperature=1 Top-K8 的输出及 RNG 均一致。

| 请求与候选设置 | 起草 ms／目标调用 | 端到端 tok/s |
| --- | ---: | ---: |
| 单请求，真实 head，七候选 | 40.162 → 39.390 | 38.18 → 38.38 |
| 单请求，约 4.48 接受回放，七候选 | 40.407 → 39.468 | 61.11 → 61.68 |
| 双请求，真实 head，七候选 | 44.052 → 42.869 | 63.81 → 64.78 |
| 双请求，约 4.45 接受回放，七候选 | 44.108 → 43.244 | 102.92 → 103.59 |
| 双请求，约 4.45 接受回放，五候选 | 43.660 → 42.833 | 104.80 → 105.34 |

[真实服务对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-lm-head-tp2.json)

部署提交 `9d4b79f` 将融合用于固定 K8 的 greedy 行及混合批，保留 BF16 logits 供采样请求使用。该版本通过 22 项 CPU 回归，8K 的 K8、K32 编译通过。 [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/9d4b79f7a58b0164810c5e14e4f2ffcecba8c688)

111 卡 7 使用发布算子及真实 rank1 权重，额外覆盖全零并列、NaN、Inf 和无效行，四种有效行数的决策与完整 BF16 logits 均逐位一致。正式入口的额外双卡短测因设备竞争退出，真实服务的 A/B 结果来自已验证的同一份融合实现。 [发布算子实测](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-lm-head-deployment-rank1.json)

发布版 `9d4b79f` 在 61 卡 3/5 的真实 27B 补测完成。TP2、BF16、512、固定 K8 五／七候选，单／双请求覆盖纯 greedy、纯采样和混合，共 10 组、每组 128 个输出 token。融合与对照的所有输出、采样 RNG、接受统计一致，greedy 与 AR 逐 token 一致。 [发布复验](validation/pypto-qwen38/tp2-round6-20261201/fixed-greedy-lm-head-deployment-tp2.json)

### 1K 配置下的起草、验证和 MTP3 设备区间

167 卡 4/5，发布版 `1a2e8f2`，TP2、BF16、同一 51-token 前缀。固定 Orthrus K8 五候选的目标验证每请求六行，MTP3 每请求四行。单次采集与无 profiler 的生成序列和保存的 AR 参考一致。表中取两 rank 中较长的主设备区间，包含该次采集中出现的同步等待，不作为正常服务的 tok/s。

| 设备区间 | 单请求 ms | 双请求 ms |
| --- | ---: | ---: |
| 原生 MTP3 全步 | 37.10 | 38.71 |
| Orthrus 起草 | 37.31 | 45.75 |
| Orthrus 目标验证 | 37.48 | 40.25 |

起草和验证各有约 11.7 ms 独占的 FFN 区间；起草另外有约 14.1–14.3 ms 投影区间。双请求起草的慢 rank 有一个 6.23 ms 首次归约区间，其余区间中位数 23.08 µs，对侧为 22.43 µs。这一次性区间需要和普通启动及采集开销分开，不能按 128 次归约外推。 [设备区间](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-1k-primary-window-attribution.json) · [归约时序](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-1k-draft-collective-windows.json)

### 两 rank 启动时间的 profiling 对照

167 卡 4/5，使用 128 个连续 M16/H5120/K3072 投影和真实的 TP2 逐行归约协议做台架。正常推理的两 rank 主机提交完成相隔约 0.27–0.32 ms，开启单次设备采集后为 0.89–1.11 ms。将采集专用的文件记录移至两个 rank 均提交之后，恢复至 0.29–0.31 ms。三种方式的 BF16 输出逐位相同，所有信号计数归零。采集记录会制造额外启动偏差，当前结果无法把真实模型时间线里的全部 6.23 ms 归因于某一项。 [启动对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-inference-profile-launch-skew-a2.json)

### 目标验证的词表投影与选词融合

111 卡 7，M16/H5120、每 rank 124160 词表、128 行目标验证决策缓冲区。使用真实 rank1 BF16 权重，并逐位比较 16 行完整 logits 和全部 128 行决策记录。有效行 1／4／7／8／12／16，覆盖全零并列、NaN、Inf 和无效尾行。

| 有效行 | 分开计算 ms | 融合 ms |
| ---: | ---: | ---: |
| 1 | 2.481 | 2.051 |
| 4 | 2.515 | 2.038 |
| 7 | 2.553 | 2.035 |
| 8 | 2.582 | 2.040 |
| 12 | 2.625 | 2.043 |
| 16 | 2.687 | 2.048 |

两路 logits 和所有决策逐位一致。候选只接固定 K8 的 M16 纯 greedy 验证，保持原来的目标 KV、接受判定和 GDN 回滚。22 项 CPU 回归通过，目标 host 两个形状编译通过。双卡服务对照另计收益。 [台架样本](validation/pypto-qwen38/tp2-round6-20261201/fixed-target-greedy-a2.json)

在相同台架加入单独将选词扫描限制为 16 行的对照。6 档有效行下该改法只节省 0.10–0.12 ms，融合另节省约 0.35–0.53 ms，三种方案的 logits 和决策均逐位一致。 [扫描范围对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-target-greedy-limited-a2.json)

K8 与 K32 的 8K 目标 host 交叉编译通过，覆盖 B1/R16 和 B32/R128。双卡验证由设备空闲检查准入，竞争轮退出并保留日志，未纳入吞吐。

### 固定 head 评测的设备外编译

61 的实验环境将 PTOAS 0.65 的 Python 包通过动态 entry point 启动，PyPTO 无法指纹化该入口，JIT 每次重新编译。用同一 wheel 的标准 console script 后，PyPTO 能识别编译器和依赖。按 K8、七候选、512 上下文的配置在设备外生成九个程序并准备全部二进制，编译耗时 426.37 秒。新进程以只读缓存复验，九个设备二进制全部命中，8.36 秒完成加载，无重新生成或编译。该数据仅衡量评测启动，解码吞吐单独统计。

内网评测的 `inference` 和 `dspark` 入口切到已发布的 `9d4b79f`。GSM8K 和 SPoC 的单、双请求四组参数已核对，均用同一对卡、K8 七候选、greedy、关闭学习器。 [内网固定推理入口](https://github.com/wangzili121/online-speculation/commit/195062a)

### 固定 K8 验证融合的双卡服务结果

61 卡 1/5，TP2、BF16、512 总上下文、K8 七候选。12 条 GSM8K 各生成 64 token。同一进程中切换目标验证的词表投影和 top-1 选词融合。受控回放仍运行完整 draft，替换候选后平均接受 4.478（单请求）和 4.449（双请求）。

| 并发和请求 | 验证 ms/调用 | 吞吐 tok/s |
| --- | ---: | ---: |
| 单请求，真实 head | 46.526 → 46.136 | 38.394 → 38.494 |
| 双请求，真实 head | 52.103 → 51.392 | 65.316 → 65.984 |
| 单请求，受控回放 | 49.320 → 48.374 | 61.298 → 62.377 |
| 双请求，受控回放 | 56.694 → 55.901 | 105.153 → 106.398 |

所有 greedy 输出匹配同并发 AR。四行和八行布局抽查共 144 行全词表 BF16 logits，逐位一致，提案数、接受数、有拒绝的轮数和验证调用数一致。temperature 1 的采样与混合批输出和 RNG 状态一致。部署提交 `08eb3bb`。 [双卡原始结果](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-fused-target-greedy-tp2.json)

### K8 双请求的分页 Attention 合批

111 卡 7，16 层连续执行，BF16，每请求 16 个物理 query 行，12 个 query head、2 个 KV head，head dim 256，物理页长 128。两请求各自使用页表及临时 K/V。比较现网顺序分别执行、同一个混合核中分配 24 个 head 任务，以及分别跳过已被历史覆盖的完整页清零。128／256／512／1024 四档有效容量，各两种历史与块宽组合。所有有效及填充输出逐位一致，每例比较 1,572,864 个 BF16 元素。

| 有效容量及两段历史长度 | 顺序 ms | 双请求合批 ms | 顺序且跳过满页清零 ms | 合批且跳过满页清零 ms |
| --- | ---: | ---: | ---: | ---: |
| 128，0／116 | 1.4012 | 1.3910 | 1.4082 | 1.3826 |
| 256，128／255 | 1.3602 | 1.3188 | 1.3604 | 1.3180 |
| 512，255／504 | 1.3967 | 1.3653 | 1.3895 | 1.3377 |
| 1024，895／1016 | 1.5387 | 1.4929 | 1.4911 | 1.4429 |

最大节省约 0.096 ms，发生在两请求均接近 1K 时，较短输入的收益更小。现网保留按请求各自选择容量的路径。 [四路原始对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-paired-attention-a2.json) · [合批复验](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-paired-attention-repeat-a2.json)

### 已发布的 K8 推理在跨页请求流上的对照

61 卡 0/1，`08eb3bb`，TP2、BF16、1024 总上下文，128-token 预填上限、256-token 批预算。12 道 GSM8K 加固定背景，输入为 511／512／767／768／895／896 token，各固定生成 64 token。三路使用同一底模、卡和逐请求 token，所有 greedy 轨迹逐 token 一致。

| 方式 | 每请求每轮平均接受 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: | ---: |
| AR | — | 18.98 | 33.19 |
| 原生 MTP3 | — | 44.29 | 64.76 |
| Orthrus K8 三候选，真实 head | 2.061 | 29.35 | 46.60 |
| Orthrus K8 五候选，真实 head | 2.336 | 30.63 | 46.94 |
| Orthrus K8 七候选，真实 head | 2.366 | 30.69 | 47.33 |
| Orthrus K8 五候选，受控回放 | 4.478 | 43.08 | 63.75 |
| Orthrus K8 七候选，受控回放 | 4.478 | 42.66 | 63.91 |
| Orthrus K8 七候选，受控回放 | 5.300 | 46.51 | 69.79 |

受控回放完整执行 draft，再替换候选 ID 以固定接受长度。4.478 时，实测最快的单请求为五候选，追平 MTP3 需再省 3.52 ms/验证调用。双请求最快为七候选，需再省 2.19 ms/验证调用。5.300 时七候选分别领先 5.0% 和 7.8%。以上吞吐包含预填，原生计数器的目标耗时也包含预填和普通解码回退，按 Orthrus 验证调用数摊销。 [汇总](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-page-matrix-summary.json) · [AR](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-page-matrix-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-page-matrix-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-page-matrix-orth8.json)

### 已发布的固定 K8 验证在 4K 下的回归

61 卡 4/5，`08eb3bb`，TP2、BF16、4096 总上下文，64-token 预填上限、128-token 批预算。错峰输入为 2047／3967 token，等长输入为 3966／3967 token，每请求生成 24 token。融合开关两路的 greedy 输出都与 AR 逐 token 一致，temperature 1 Top-K8、Top-P 0.95 和混合请求的输出与 RNG 一致。等长组实际覆盖两个请求同时执行的四行和八行验证。 [错峰原始结果](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-long-verifier-staggered-tp2.json) · [等长原始结果](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-long-verifier-paired-tp2.json)

### 长短请求同批时拆开预填与投机解码

61 卡 0/1，`08eb3bb`，TP2、BF16、1024 总上下文，固定 K8 七候选。4 对 GSM8K 输入长度为 119–128／870–896 token，各生成 64 token。现有运行器对同时有预填和解码的批次使用普通 target 运行。候选把这类批次拆为两个设备调用，让解码请求继续投机。四个对照臂均与 AR 逐 token 相同，各有 24 个混合批次。真实 head 吞吐 41.28→42.16 tok/s，短请求平均 TPOT 38.96→33.66 ms，长请求平均 TTFT 1275.38→1303.63 ms。高接受回放吞吐 57.03→57.29 tok/s。保留该调度方案的延迟与吞吐数据，待更多请求组合确认取舍。 [调度原始结果](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-mixed-prefill-split-tp2.json)

### K8 将共享 KV 的两个 query head 放进同一物理 tile

111 卡 7，16 层连续执行，BF16，每请求 8 个有效 query 行，Q/KV head 为 12/2，head dim 256，页长 128。把共享同一 KV head 的两个 query head 的 8 行放入一个 M16 tile。对照按请求顺序、两个请求合批、预先排好 query、设备内排布与还原。查询实际行的 786,432 个 BF16 元素在每个用例逐位一致。

| 有效容量及两段历史长度 | 顺序 ms | 双请求合批 ms | 两个 head 共用物理 tile，含设备排布 ms |
| --- | ---: | ---: | ---: |
| 128，0／116 | 1.4187 | 1.4001 | 1.1236 |
| 512，255／504 | 1.4214 | 1.4005 | 1.1162 |
| 1024，895／1016 | 1.5766 | 1.5486 | 1.1943 |

16 层合计节省约 0.29–0.38 ms。全模型候选仅在固定 K8 的两个请求选中同一历史容量时用这条路径。 [原始算子对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-gqa-query-packing-a2.json)

在 61 卡 4/5 的同进程全模型对照中，TP2、BF16、1024 总上下文，固定 K8 七候选，12 个输入长 111–896 token，每请求生成 48 token。真实 head 中 73 次双请求起草进入候选、4 次因历史容量不同保留原计算。起草 43.35→42.91 ms/验证调用，吞吐 46.37→46.48 tok/s。平均接受 4.865 的受控回放中 47 次进入候选、1 次走原路径，起草 43.57→44.15 ms/验证调用，吞吐 68.42→65.99 tok/s。同轮目标侧含预填的计时也有波动，无法将端到端差异全部归于 Attention。所有 greedy 输出与 AR 一致，96 行 draft 全词表 logits、接受数、temperature 1 与混合批的输出和 RNG 一致。由于没有稳定的全模型收益，保持现有部署路径。 [全模型对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-gqa-query-packing-tp2.json)

### 固定 K8 词表投影的任务数与主机选词合并

111 卡 7，发布版 `08eb3bb`，rank 1 的真实 BF16 权重，M16/H5120、本地词表 124160，有效行数 1／4／7／8／12／16。分块宽度 128、K tile 512、两级流水下，将任务数由 64 调为 40 或 60。40 任务在六种形状节省 0.126–0.161 ms，60 任务节省 0.113–0.170 ms。16 行 BF16 logits 与 128 行选词记录在每种形状均逐位匹配，包含零值并列、NaN、Inf 和无效行。N160 未改善耗时，N256/K512 两级流水超出 A2 的 Mat 内存，改为单级后变慢。仅省略 greedy 全词表写回约节省 0.012–0.042 ms。[任务数对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-greedy-panel-schedule-a2.json) · [分块对照](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-greedy-panel-width-a2.json) · [编译容量记录](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-greedy-panel-width-capacity-a2.json)

167 ARM 主机，在共享内存上对两 rank 选词记录做数组校验和并列归并。对 128 行验证缓冲，1／5／14／16 个有效行均省约 0.21–0.26 ms，16 行起草缓冲收益随形状变化。七种形状的有效输出、顺序及 595 个异常输入的处理均与发布版一致。两项候选的端到端吞吐还需实测。停止本轮时，双卡分阶段对照尚未完成，因此发布分支继续使用 `08eb3bb`。[主机原始数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-k8-host-decision-merge-a2.json)

### 复用 Qwen3.8 上游的预填权重读取和验证任务参数

上游 `eb40dba` 的单请求预填允许相邻行块共用权重读取。Orthrus 候选给主模型预填接入 GDN Q/Z 与 FFN 配对投影，以及保持 rank 顺序的 GDN 输出投影归约。单请求固定 K8 的纯 greedy 验证可以缓存 L3 任务参数，每轮仍提交新任务并完成原同步，目标缓冲更换时清空缓存。

111 卡 7、rank 0 真实 BF16 权重，隐藏维 5120、FFN 本地宽度 8704，四层连续执行。512／1024／1536 行的 Q/Z 投影耗时分别为 4.573→2.002、7.786→2.865、11.145→3.820 ms，FFN 为 6.474→3.647、11.802→6.098、17.550→8.933 ms。Q/Z BF16、FFN 中间 BF16 和下投影 FP32 均逐位一致。128 行可用宽 Q/Z 投影，1.901→1.254 ms。256 行配对 Q/Z 和 FFN 分别为 2.820→1.310 和 3.551→2.205 ms，逐位一致。128／256 行还有独立的整机验收。 [512–1536 行](validation/pypto-qwen38/tp2-round6-20261201/upstream-paired-prefill-a2.json) · [128 行](validation/pypto-qwen38/tp2-round6-20261201/upstream-wide-prefill-128-a2.json) · [256 行](validation/pypto-qwen38/tp2-round6-20261201/upstream-paired-prefill-256-a2.json)

61 卡 5/6、真实 27B、TP2/BF16、最大上下文 2048、预填上限和总批预算 1536、固定 K8 七候选、同一历史 head。127／128／512／768／1024／1536 token 的输入来自相同请求，输出各 48 token。上游适配基线 `fe2caa5` 与优化候选 `b3012cb` 的全部输出、接受计数及 temperature 1 Top-K8 的采样随机状态相同。

| 实际请求 | 输出吞吐 tok/s | TTFT P50 ms |
| --- | ---: | ---: |
| 单请求 greedy | 30.97 → 32.96 | 334.88 → 258.69 |
| 单请求 temperature 1 | 16.14 → 16.99 | 449.58 → 363.15 |
| 双请求 greedy | 42.90 → 42.93 | 621.12 → 621.92 |
| 双请求 temperature 1 | 19.93 → 19.80 | 858.50 → 857.64 |

单请求 512／768／1024／1536 行的目标预填实测减少约 23%–25%。双请求预填沿用原有编排，未观察到稳定收益。此轮验证的是两项改动一起接入的效果，验证任务参数缓存的单独收益尚待单独测量。 [基线](validation/pypto-qwen38/tp2-round6-20261201/upstream-prefill-orthrus-base.json) · [优化候选](validation/pypto-qwen38/tp2-round6-20261201/upstream-prefill-orthrus-optimized.json)

### 上游新版 AR／MTP3 与已验证 Orthrus 的同卡基线

61 卡 5/6、TP2、BF16、最大上下文 1024、预填上限 128、总批预算 256。用上游原生 `3e5d21c` 运行 AR 和 MTP3，用已验证的 `08eb3bb` 运行 Orthrus。12 个跨页 GSM8K 输入为 511–896 token，每请求输出 64 token。各原生和 Orthrus 路径的 greedy 序列与同并发 AR 逐 token 一致。

| 模式 | 单请求 tok/s | 双请求 tok/s |
| --- | ---: | ---: |
| 原生 AR | 18.98 | 32.91 |
| 原生 MTP3 | 45.66 | 65.37 |
| Orthrus 三候选，历史 head | 29.40 | 46.62 |
| Orthrus 实测最快，历史 head | 30.82 | 47.54 |
| Orthrus 受控约 4.48 接受，最快档 | 43.19 | 64.45 |
| Orthrus 受控约 5.30 接受，七候选 | 46.65 | 69.27 |

受控组实际执行 Orthrus 起草，再替换候选 ID 控制接受前缀。以七候选两点线性插值，追平当前 MTP3 约需平均接受 5.09／4.67 个候选。严格使用此请求流和配置解读该估算。正式三路对照与上节 2048／1536 预填优化 A/B 是两组独立实验。 [三路原始汇总](validation/pypto-qwen38/tp2-round6-20261201/upstream-3e5d21c-fixed-summary.json)

### 短块和双请求合批继续复用预填投影

在已对照的 `b3012cb` 上，`421bba2` 增加 128 行 GDN 宽投影、256 行配对 Q/Z 和 FFN，并对齐承接双请求打包后的 256 倍数物理行。双请求仅替换逐行独立的投影和 FFN，GDN 状态推进、归一化和 TP 归约沿用原路径。短块控制改用嵌套标量分支以适配当前 PTOAS。

61 卡 5/6，沿用前述 2048／1536、固定 K8 七候选、同一真实 head 的请求和测量，三个版本的 greedy、temperature 1 Top-K8 每个 token、接受计数和采样随机状态都一致。最早适配基线到最终候选的结果如下。

| 实际请求 | 输出吞吐 tok/s | TTFT P50 ms |
| --- | ---: | ---: |
| 单请求 greedy | 30.97 → 33.29 | 334.88 → 257.45 |
| 单请求 temperature 1 | 16.14 → 16.77 | 449.58 → 357.75 |
| 双请求 greedy | 42.90 → 45.32 | 621.12 → 499.91 |
| 双请求 temperature 1 | 19.93 → 20.30 | 858.50 → 705.01 |

独立诊断固定 K8 单请求 greedy 的 10 次实际验证中只构建 2 个任务参数包，诊断生成序列与相同请求的基线前缀一致。冷工具链运行的全部 9 个 A2 程序编译通过，23 项 serving CPU 回归通过。 [双请求实测和缓存诊断](validation/pypto-qwen38/tp2-round6-20261201/upstream-prefill-orthrus-packed.json)

### TP2 最新 Orthrus 与原生 MTP3 的接受数交叉点

在 61 的同一对 A2（5、6）上，使用 `421bba2` 重跑 K8、七候选 Orthrus，对照同卡原生 `3e5d21c` 的 AR 和 MTP3。配置为 BF16、TP2、greedy，12 条 GSM8K 请求的输入为 511–896 token，每条固定生成 64 token。六组 Orthrus 输出、原生 MTP3 输出均与相同并发下的 AR 逐 token 一致。

| 并发 | AR 吞吐 | MTP3 吞吐 | 受控接受数与 Orthrus 吞吐（tok/s） | 插值追平 |
| --- | ---: | ---: | --- | ---: |
| 1 | 18.98 | 45.66 | 3.50 → 38.37；4.48 → 44.23；5.30 → 47.27 | 4.86 |
| 2 | 32.91 | 65.37 | 3.50 → 62.67；4.48 → 68.38；5.30 → 75.96 | 3.96 |

接受数按请求的验证轮次统计，只计被接受的 draft 候选。每轮实际执行 draft、验证与提交，通过回放 AR token ID 控制接受数。交叉点由吞吐最接近且分居 MTP3 两侧的实测点线性插值得到。结果适用于本次请求形状和并发，训练 head 的自然接受分布仍需单独端到端复测。 [原始 Orthrus 输出](validation/pypto-qwen38/tp2-round6-20261201/upstream-421bba2-fixed-orth8.json) · [三路汇总](validation/pypto-qwen38/tp2-round6-20261201/upstream-421bba2-fixed-summary.json) · [插值记录](validation/pypto-qwen38/tp2-round6-20261201/upstream-421bba2-crossover.json)

### 单请求预填补齐最后一个 128 行 tile

Orthrus 将该配对读权重路径扩展到仅有一个 128 行尾块的单请求预填，以及最后一个不足 128 行、物理分配仍为 128 行的场景。GDN Q/Z 使用已有的成对投影和尾 tile，FFN 下投影补算最后一个 128 行 tile。验证回读对较大的共享记录缓冲进行向量化检查，异常记录交回原有校验。

111 A2 卡 7 上使用真实 rank 0 BF16 权重，四层连续运行。384 行的 Q/Z 为 3.651→1.613 ms，FFN 为 4.883→2.939 ms。640 行的 Q/Z 为 5.269→1.965 ms，FFN 为 7.796→4.397 ms。四组的 Q/Z BF16、FFN 中间 BF16 及下投影 FP32 全部逐位一致。 [单卡原始数据](validation/pypto-qwen38/tp2-round6-20261201/single-prefill-384-640-a2.json)

61 A2 卡 2/6、BF16、TP2、2048 上下文、1536 预填上限和 token 预算、K8 七候选，冻结同一 head。greedy 13 条 113–896 token 输入，各输出 48 token。temperature 1 Top-K8 取其中四条。两臂输出、接受数和采样随机状态完全一致。P95 描述本组请求的样本分位数。

| 单请求 | tok/s | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms | TPOT P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| greedy | 34.63 → 35.84 | 216.76 → 181.33 | 446.67 → 357.93 | 25.32 → 24.80 | 27.52 → 27.16 |
| temperature 1 | 16.64 → 17.09 | 247.13 → 218.78 | 376.22 → 314.26 | 56.28 → 55.15 | 58.69 → 58.45 |

收益以预填为主。greedy 中三个 384 行预填合计 642.62→536.04 ms，两个 640 行合计 658.37→534.05 ms。部署源码为 `01532e2`。 [基线](validation/pypto-qwen38/tp2-round6-20261201/single-prefill-coverage-base.json) · [优化](validation/pypto-qwen38/tp2-round6-20261201/single-prefill-coverage-optimized.json)

### 单请求将起草 FFN 归约与下一层 RMSNorm 合并

固定 K8 单请求起草在 FFN 逐行 TP 归约和残差加法之后直接计算下一层的输入 RMSNorm。保留原有 BF16 舍入位置和 40 组归约顺序。第一层输入与最后一层输出保持原路径。

61 A2 卡 2/4、BF16 TP2、2048 上下文、1536 预填上限和 token 预算、K8 七候选。两路同实例并用已发布的预填优化，固定同一 head。greedy 为六条 113–768 token 输入，每条固定输出 48。temperature 1 Top-K8 用其中三条。两路输出、接受数和采样随机状态完全一致，同一前缀和状态下抽查 7 行完整 BF16 draft logits 逐位一致。

| 单请求 | 起草 ms/验证调用 | tok/s | TPOT P50 ms | TPOT P95 ms |
| --- | ---: | ---: | ---: | ---: |
| greedy | 40.06 → 38.71 | 35.29 → 35.75 | 25.38 → 24.95 | 28.84 → 28.47 |
| temperature 1 | 79.75 → 78.66 | 18.16 → 18.26 | 52.44 → 52.21 | 54.59 → 54.22 |

起草统计包括采样提案阶段，按验证调用摊销。该次 greedy 的 TTFT P50 160.56→161.35 ms，变化小于 1%。部署提交 `bcee7c8`。 [原始数据](validation/pypto-qwen38/tp2-round6-20261201/single-draft-next-norm-tp2.json)

### 四请求共用一轮层权重读取

固定 K8 可将四条独立的 draft 各压紧到八行，以 M32 同时执行投影和 FFN。每条请求保留自己的页表、历史末尾和 GDN 状态。四行 verifier 仍按请求分别处理接受边界，尾批由已有的一／二请求 draft 承接。该配置按显式四请求并发开启。

61 A2 卡 0/1、27B BF16 TP2、上下文 1024、每请求预填 64、总预算 256、K8 七候选、q4 verifier。同一进程使用相同固定 head，12 条 59–562 token GSM8K 请求各输出 64 token，闭环按完成顺序补请求。配对基线验证仍合批。四请求路径包括 49 次四条合批、3 次双条和 7 次单条起草。数值为这 12 条请求的样本分位数。

| 并发 4 | tok/s | TTFT P50 ms | TTFT P95 ms | TPOT P50 ms | TPOT P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| AR | 59.36 | 705.00 | 1757.94 | 53.11 | 64.88 |
| 两组各两条起草 | 59.11 | 659.07 | 1405.95 | 53.57 | 68.98 |
| 四条一次起草 | 67.33 | 659.85 | 1430.33 | 44.68 | 59.55 |

四条合批较配对基线吞吐提升 13.9%，TPOT P50/P95 分别下降 16.6%/13.7%，TTFT P95 增加 1.7%。B1、B2、B4 greedy 输出均与各自 AR 逐 token 一致，两个固定种子的混合 temperature 0／1 Top-K8 用例对配对基线的输出和随机状态一致。闭环调度下配对／合批的接受数为 478／479，验证轮次为 206／209。该版本采用独立的标量控制参数及整块 TP 归约。前一候选在另一卡对上的首次合批阶段触发设备故障，本轮结果并未单独归因。部署提交 `1c88b72`。 [原始数据](validation/pypto-qwen38/tp2-round6-20261201/four-way-draft-tp2.json)

发布版补跑 23 项 CPU 测试及同一对 A2 的一／二请求 q8 回归。四条输入 64–377 token，各输出 32 token。两档 greedy 与 AR 逐 token 一致，temperature 1 Top-K8 混批两轮使用同一随机种子，输出和随机状态一致。 [回归原始数据](validation/pypto-qwen38/tp2-round6-20261201/four-way-q8-regression-tp2.json)

### 同卡 B1 至 B4 的原生 MTP3 吞吐交叉点

61 A2 卡 0/1、BF16 TP2、greedy、1024 总上下文、128 预填上限、256 token 总预算。固定批次按波次提交 12 条 511–896 token 的 GSM8K 请求，各生成 64 token。原生 MTP3 使用 `3e5d21c`，Orthrus 使用 `1c88b72` 的固定 K8 七候选。B1/B2 使用 q8 verifier，B3/B4 使用 q4 verifier。每轮完整执行 draft 前向，再用同并发下的原生输出做受控接受回放。全部实测输出与对应 MTP3 逐 token 一致。

| 并发 | MTP3 tok/s | Orthrus 较低实测点 | Orthrus 过线实测点 | 线性插值估计 |
| --- | ---: | --- | --- | ---: |
| 1 | 45.53 | 4.25 → 43.54 tok/s | 5.30 → 48.70 tok/s | 4.66 |
| 2 | 65.27 | 3.50 → 62.80 tok/s | 4.25 → 68.62 tok/s | 3.82 |
| 3 | 69.95 | 6.93 → 60.18 tok/s，七候选全接受的回放档位 | — | — |
| 4 | 85.79 | 5.25 → 82.91 tok/s | 5.99 → 86.98 tok/s | 5.78 |

接受数只计被接受的 draft token，平均值包含序列尾部的少候选轮次。插值用于本次工作负载，实际 head 的候选分布需要复测。并发 2 下，同为平均接受 5.30 时，单／双的起草调用为 120／60 次，每次起草 38.33／43.49 ms。并发 3 的全接受回放是 28 次两条加 32 次单条起草，目标验证 64 次。并发 4 的 5.99 档实际起草 24 次四条和 3 次两条，目标验证 51 次。 [MTP3 原始数据](validation/pypto-qwen38/tp2-round6-20261201/fixed-concurrency-crossover-mtp3.json) · [B1/B2 回放](validation/pypto-qwen38/tp2-round6-20261201/fixed-concurrency-crossover-small.json) · [B3/B4 回放](validation/pypto-qwen38/tp2-round6-20261201/fixed-concurrency-crossover-large.json) · [结果汇总](validation/pypto-qwen38/tp2-round6-20261201/fixed-concurrency-crossover-summary.json)

同卡同进程再隔离 B3 的起草分组。实验把三条独立的起草放进现有四条的计算图，第四个临时槽完成计算后丢弃，验证及状态提交继续使用原来的 q4 路径。平均接受 6.02 时，吞吐 57.43→61.62 tok/s，合计起草时间 2.782→1.913 s，验证仍为 68 次。平均接受 6.93 时，吞吐 60.02→63.66 tok/s，合计起草时间 2.443→1.689 s，验证仍为 64 次。输出、接受数和轮次均一致。合批起草减少了开销，合批后的两档均低于原生 MTP3 的 69.95 tok/s。此对照只用于测量起草分组的影响。 [B3 隔离试验](validation/pypto-qwen38/tp2-round6-20261201/fixed-concurrency-three-draft-attribution.json)

### 四请求八行验证和 M32 投影

Wide verifier 的 GDN 卷积与递推快照使用同一请求容量作为索引步长，覆盖 inline 恢复和独立恢复。LM 头保留每请求八行的连续布局。四请求使用原生已有的 32 行 Q/Z 和 QKV 投影，单／双请求保留 16 行路径。固定 K8 可用一个 max-num-seqs=4 的服务分别压并发 1、2、4。

61 A2 卡 0/1、BF16 TP2、固定 head、1024 总上下文、128 预填、256 token 预算。12 条 511–896 token 输入各生成 64 token，使用固定波次。q4 和两种 q8 路径同进程对照。相同的上游 MTP3 基线为 85.79 tok/s。

| 并发 4 请求 | 每轮平均接受 | q4 tok/s | q8 tok/s | q8 加 M32 投影 tok/s | q4→优化 q8 验证调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 真实历史 head | 2.386 | 61.78 | 65.52 | 65.81 | 90→58 |
| 受控回放 | 4.306 | 76.34 | 84.13 | 84.45 | 69→36 |
| 受控回放 | 5.990 | 87.08 | 94.13 | 94.48 | 51→27 |

两档回放线性插值约在平均接受 4.53 个时追平同卡 MTP3。实际 head 接受分布须另测。并发 1、2、3、4 对应的 greedy 序列均与同并发原生参考一致。连续拒绝、错开接受长度及混合温度 0/1 的输出与采样 RNG 通过校验，23 项 CPU 回归通过。部署提交 `e758482`。 [整机原始记录](validation/pypto-qwen38/tp2-round6-20261201/scalable-wide-verifier-b4.json)

### 四请求 verifier 词表投影与 greedy top-1 融合

在 32 行 greedy 验证路径上，词表投影保留 BF16 舍入，并在同一计算图内产出每个 rank 的 top-1。使用同一对 A2、TP2、同一批输入和同一个进程，开关融合路径做对照。两边的验证调用次数和输出逐 token 一致。

| 并发 4 请求 | 平均接受 | 分开计算 tok/s | 融合 tok/s | 吞吐变化 | TPOT P50（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 真实历史 head | 2.386 | 65.35 | 65.77 | +0.64% | 39.30 → 38.86 |
| 受控回放 | 4.512 | 82.08 | 83.32 | +1.52% | 27.04 → 25.95 |
| 受控回放 | 5.990 | 93.32 | 94.05 | +0.78% | 21.68 → 21.64 |

同卡 MTP3 为 85.79 tok/s。两轮受控回放记录显示，候选接受长度的分布也会影响吞吐，单一平均接受数只能用于近似估计。并发 1、2 的输出逐 token 回归和混合温度 0/1 的输出及随机数状态校验通过。部署提交 `e1a0f70` 中三份执行源码的 SHA256 与实机文件逐一相符。原始记录的 release 字段在修正编译包装前生成，保留原值。 [实机原始记录](validation/pypto-qwen38/tp2-round6-20261201/wide-m32-greedy.json)

### TP2 八请求容量及起草合批

固定 K8、七候选、BF16、A2 两卡、并发容量 8、1024 总上下文、128 预填上限和 256 token 总预算。12 条 511–896 token GSM8K 请求各生成 64 token。纯 AR 与 MTP3 来自原生 `3e5d21c`。候选 `6c794f2` 为每条请求保留独立状态，三条使用有填充槽的四路草稿图，八条使用两个四路组并一次发送验证批。不同采样组各自保留设备 logits。首次八请求提交暴露 host view 注册遗漏，现已统一调度、缓冲和指标使用的批形状。26 项 CPU 测试通过。

| 并发 | AR tok/s | 自然接受数 | 自然 head tok/s | 接近 4.8 的回放接受数 | 回放 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.91 | 2.366 | 32.17 | 4.727 | 46.24 |
| 2 | 33.07 | 2.366 | 50.32 | 4.727 | 72.39 |
| 3 | 38.57 | 2.349 | 48.04 | — | — |
| 4 | 51.83 | 2.386 | 66.74 | 4.659 | 86.99 |
| 5 | 49.18 | 2.325 | 52.46 | 4.669 | 67.64 |
| 6 | 63.50 | 2.347 | 53.29 | 4.845 | 66.57 |
| 7 | 59.95 | 2.321 | 55.55 | 4.678 | 68.99 |
| 8 | 63.99 | 2.403 | 62.67 | 4.693 | 77.36 |

并发 8 的 4.693 接受回放中，四路分组较两路分组由 71.11 提到 77.36 tok/s，目标验证都是 22 次。1/2/4/5/6/7/8 的对照输出与同并发原生 AR 一致。3、7 和 8 并发的混合温度 0/1 测试比较两种草稿分组，输出及随机状态一致。

同卡原生 MTP3 固定波次在 1/2/3/4/5/6/7/8 并发分别为 45.64、64.98、67.21、85.43、81.08、91.38、88.89、93.11 tok/s。前三档达标点分别出现在并发 1/2/4，实测接受数为 4.727、4.727、4.659。并发 6/7/8 的 MTP3 输出与同并发 AR 一致，并发 3/5 的 MTP3 输出各有一处分叉。存在分叉的吞吐保留为诊断信号。真实 head 的每轮平均接受数约为 2.3–2.4，以上达标点使用受控回放。

三并发的 Orthrus 第六条输入在第六个输出 token 发生分叉。该请求的 64 个输出与原生 AR 并发 6/7/8 完全相同。把每条请求的预填充上限从 128 改成 32 后，原生 MTP3 在并发 3/6/7/8 及八并发持续补请求均与同配置 AR 逐 token 一致。两个上限有不同的吞吐，固定 32 仅作数值归因，单独记录。

保持物理 K8，七候选改为五候选时，单／四／八并发回放为 46.24→46.55／86.99→87.49／77.36→77.27 tok/s，平均接受数在各对照内相同。持续补请求时，把混合批拆为两个设备调用保留投机，真实 head 双／四／八并发为 40.50→48.66／58.70→49.78／54.90→46.76 tok/s。两臂输出与同并发 AR 一致。默认策略仍沿用混合批回退，拆分只在本次对照使用。 [Orthrus 原始数据](validation/pypto-qwen38/tp2-round7-20261205/concurrency-grouped-orth.json) · [AR 原始数据](validation/pypto-qwen38/tp2-round7-20261205/concurrency-ar.json) · [MTP3 原始数据](validation/pypto-qwen38/tp2-round7-20261205/concurrency-mtp3.json) · [同卡汇总](validation/pypto-qwen38/tp2-round7-20261205/concurrency-summary.json)

### K8 多请求分页 Attention

逐请求版为每条请求分别启动 Attention，并把每块的前八行写回整批。候选把请求和 Q head 的组合作为设备任务，按请求读取页表、历史 KV 和本块临时 KV，门控后直接写入对应请求的八行。计算沿用原有 BF16 舍入点。独立对照在 111 卡 7 运行，使用 BF16、12 Q heads、2 KV heads、head dim 256、页长 128 和 1024 总位置容量。每个形状交错运行 30 次，输入权重和缓存驻留，表中为提交调用耗时中位数。设备窗口每臂记录一次。

| 请求数 | 历史长度范围 | 驻留提交（μs） | 设备窗口（μs） | 两版最大绝对差 |
| --- | --- | ---: | ---: | ---: |
| 4 | 17–503 | 1134.60 → 1125.98 | 86.52 → 79.74 | 0 |
| 4 | 511–896 | 1138.32 → 1109.28 | 113.74 → 81.70 | 0 |
| 8 | 0–769 | 1185.40 → 1158.72 | 180.72 → 131.42 | 0 |
| 8 | 511–896 | 1238.47 → 1175.59 | 199.86 → 135.92 | 0 |

四组与 Torch 参考的最大绝对差为 0.0001221。最长一组的设备窗口下降 32.0%，驻留提交下降 5.1%。这个对照只覆盖一层 Full Attention。原始分组服务在八并发约 4.7 接受时，整批生成开销 9.93 秒，起草约 1.64 秒，同卡 MTP3 为约 8.25 秒。还需要降低混合预填、目标验证或两者的开销。 [计时与精度](validation/pypto-qwen38/tp2-round7-20261205/batched-paged-attention.json) · [候选补丁](validation/pypto-qwen38/tp2-round7-20261205/batched-paged-attention.patch)

### 八行 verifier 的 GDN 核心分配

原先宽递推将每请求 24 个 value head 的任务网格限制为 64 个 AIV 任务。候选沿用窄 verifier 已有的设备 AIV 数量查询，增加高并发的任务并行度。111 卡 7 的单卡对照执行全部 48 层递推，使用物理 B8/M64、head dim 128、非零 FP32 历史状态和原有快照布局。各交错试验的重复计时只包含设备提交，计时前恢复相同输入状态。

| 有效请求和验证行 | 原版（ms） | 候选（ms） |
| --- | ---: | ---: |
| 4 请求，各 8 行 | 6.78 | 6.71 |
| 6 请求，各 8 行 | 9.62 | 8.22 |
| 8 请求，各 8 行 | 10.88 | 9.46 |
| 8 请求，分别 2/7/5/8/4/3/6/1 行 | 7.89 | 7.00 |

全部有效 BF16 输出、FP32 最终状态、各接受位置的 FP32 快照逐位一致。六路和八路满块下降 14.5% 和 13.0%。数字仅覆盖 GDN 递推，待随目标侧宽投影和 TP 归约做整机验证。 [实机数据](validation/pypto-qwen38/tp2-round7-20261205/wide-verifier-gdn-aiv.json) · [候选补丁](validation/pypto-qwen38/tp2-round7-20261205/wide-verifier-gdn-aiv.patch)

### 单趟八路起草与宽验证对照

同两张 A2、TP2、固定 K8、1024 总上下文、128 预填上限、256 token 步预算。同一进程切换四路分组和单趟最多八路，继续用相同 head、12 条 GSM8K 输入及各 64 输出 token。五到八并发的自然 head 和受控回放分别匹配同并发 AR。七路和八路的混合温度 0/1 对照在两种分组下返回相同 token，随机数状态逐请求一致。

| 并发 | 回放平均接受 | 四路分组 tok/s | 单趟八路 tok/s | 再加宽投影 tok/s | 同卡原生 MTP3 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 4.669 | 66.41 | 70.51 | — | 81.08（输出有一处 AR 分叉） |
| 6 | 4.845 | 66.54 | 69.70 | 70.61 | 91.38 |
| 7 | 4.678 | 68.72 | 72.66 | — | 88.89 |
| 8 | 4.693 | 76.62 | 79.50 | 80.23 | 93.11 |

自然 head 的八并发吞吐从 63.15 提升到 66.30 tok/s，平均每轮接受 2.403。八并发回放的单趟宽投影用时 9.57 秒，其中预填和普通解码约 6.75 秒，专门验证约 1.39 秒，起草约 1.31 秒。发布提交 e340f05 启用短上下文的八路起草。此提交使用原验证投影，48/64 行宽投影另作对照。

固定每请求 32 个预填 token 后，三、六、七、八并发和八并发连续补请求均与相同分块的原生 AR 和 MTP3 逐 token 一致。三并发在平均接受 4.683 时为 45.79 对 45.85 tok/s，八并发在平均接受 4.758 时为 62.21 对 65.97 tok/s。固定分块用于复查数值差异，其性能与 128 上限分开记录。

八条请求从固定状态分别比较 q1 和 q8，覆盖分页边界两侧，以及接受 1 到 8 个验证位置。64 行全词表 logits、接受后 KV、GDN 卷积和 FP32 递推状态、以及恢复后的下一行 logits 均逐位相同，原投影和 48/64 行宽投影均通过。发生过分叉的 896-token 输入单独复验，固定历史状态下在 5/6/7 个保留位置也完全一致。 [实机数据](validation/pypto-qwen38/tp2-round7-20261205/concurrency-eight-draft.json) · [部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/e340f05)

### 复用原生预填分块与目标模型 TP 归约

61 卡 0/1、BF16 TP2、相同 12 条 GSM8K、1K 总上下文、128 预填上限和 256 token 步预算。在单趟八路起草上，目标验证可以复用原生 MTP 的 M48/M64 投影、分组 TP 归约和残差/RMSNorm。另一项候选在含预填的普通目标调用中复用上游的宽分块。各方案在同一进程中执行，八路起草已使用合批分页 Attention。

| 请求模式 | 平均接受数 | 对照 tok/s | 只启用原生预填分块 tok/s | 组合 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 八并发固定波次，受控回放 | 4.693 | 77.31 | 86.94 | 89.78 |
| 八并发固定波次，自然 head | 2.403 | 66.27 | 72.47 | 74.19 |
| 八并发持续补请求，自然 head | 记录见原始数据 | 59.29 | 71.36 | 72.19 |

八并发受控回放中，预填和普通解码由 6.81 降到 5.84 秒，纯验证由 1.45 降到 1.26 秒。原生 MTP3 固定波次为 93.11 tok/s，组合候选低 3.6%。四、六并发只切换目标 TP 的部分分别由 86.80 增到 87.94、68.26 增到 72.43 tok/s。所有受控及自然用例均匹配相同请求轨迹下的 AR，三种目标规约的跨页回滚和下一步全词表 logits 逐位一致。 [实机数据](validation/pypto-qwen38/tp2-round7-20261205/concurrency-native-prefill-and-tp.json)

### 在一次目标前向中处理预填和投机验证

候选用同一个目标前向执行预填和 K8 验证。两组共享投影、FFN 和分页注意力，GDN 根据当步角色分别处理。预填提交完整分块。验证保存中间快照，拒绝时按各自的接受前缀恢复。27 项 CPU 测试通过，其中包括两种请求行顺序下的提交与回滚。

同一模型和卡对上，关闭混合前向的八路连续补请求对照为 64.52 tok/s，平均接受 4.824，输出匹配 AR。打开后，暖机首个混合批触发 `Packed greedy producer reported invalid logits`。此次没有得到混合前向的吞吐点，候选未进入部署代码。 [已完成的对照](validation/pypto-qwen38/tp2-round7-20261205/concurrency-mixed-forward-partial.json)

### 五、六路起草使用 48 行，及六、八并发交叉点

61 卡 0/1、BF16 TP2、相同 12 条 GSM8K 输入及目标预填和验证配置。K8 时五、六个请求可以在 48 行完成起草。对应候选使用原生 NZ gate/up 运算，调整投影和 TP 回传前的块形状。旧方案把同一批请求填充到 64 行。19 个实测用例全部和相同并发的 AR 逐 token 一致，26 项 CPU 通过。

| 并发 | 候选来源 | 平均接受 | 填充 64 行 tok/s | 48 行候选 tok/s |
| --- | --- | ---: | ---: | ---: |
| 5 | 受控回放 | 4.669 | 83.04 | 83.88 |
| 5 | 真实历史 head | 2.325 | 64.26 | 64.95 |
| 6 | 受控回放 | 4.845 | 88.83 | 89.54 |
| 6 | 真实历史 head | 2.347 | 71.43 | 72.02 |
| 6 | 受控回放 | 6.156 | 94.25 | 94.82 |

六并发的 4.845 档起草总耗时由 1.321 降至 1.258 秒，目标预填和验证合计约 7.21 秒。七并发的实测是平均 4.678、88.44 tok/s，原生 MTP3 为 88.89 tok/s。八并发在平均 4.972、6.011 时分别为 88.04、96.27 tok/s，原生 MTP3 为 93.11 tok/s。同一候选的两个实测点线性插值，六并发约 5.30、八并发约 5.61；档位之间的候选长度和退化为普通解码的比例不同，交叉点只用于这个工作负载。五并发的 MTP3 有一处分叉，保留其吞吐作为诊断。单、双、四并发的原生预填对照均逐 token 一致，独立收益在约 ±1% 内。 [数据与阶段时间](validation/pypto-qwen38/tp2-round7-20261205/concurrency-six-request-draft.json) · [48 行候选差异](validation/pypto-qwen38/tp2-round7-20261205/m48-draft.patch)

### 部署版本复验

部署版 `acac9c0` 在固定 head、K8、greedy、1K 总上下文下复用原生预填分块和目标验证的宽 TP 归约。部署依旧自动选择起草形状。48 行和独立分页合批候选继续保留为实验数据。代码编译 11 个程序，26 项 CPU 测试通过。实机运行同卡同配置的七个定长波次、一个额外八并发接受档位和一个真实 head 八并发补请求用例，九个用例均匹配同请求轨迹的 AR。

| 固定波次并发 | 受控平均接受 | Orthrus tok/s | 原生 MTP3 tok/s |
| --- | ---: | ---: | ---: |
| 1 | 4.727 | 46.29 | 45.64 |
| 2 | 4.727 | 72.78 | 64.98 |
| 4 | 4.659 | 87.48 | 85.43 |
| 5 | 4.669 | 82.81 | 81.08（MTP3 与 AR 有一处分叉） |
| 6 | 4.845 | 88.75 | 91.38 |
| 7 | 4.678 | 87.76 | 88.89 |
| 8 | 4.693 | 88.02 | 93.11 |
| 8 | 6.011 | 95.96 | 93.11 |

同一部署版的八并发持续补请求，真实 head 平均接受 2.345，吞吐 72.06 tok/s。固定波次的吞吐不能作为持续补请求结果。 [部署源码](https://github.com/wangzili121/Qwen3.8-27B/commit/acac9c0) · [实机数据](validation/pypto-qwen38/tp2-round7-20261205/concurrency-native-tuned-release.json)

### 24 条请求连续补位

使用另一批 24 条 GSM8K 请求，按前一条完成即提交下一条的方式保持四或八并发，输入 511–896 token，每条固定生成 64 token。61 卡 0/1、BF16 TP2、1K 上下文、128 预填上限、256 token 步预算。三种方法的 prompt ID、模型索引、设备、采样、上下文和输出长度校验一致。Orthrus 使用 `acac9c0`，原生 AR/MTP 使用 `3e5d21c`。

| 并发 | AR tok/s | MTP3 tok/s | Orthrus 历史 head tok/s（平均接受） | Orthrus 受控档 tok/s（实际接受） |
| --- | ---: | ---: | ---: | ---: |
| 4 | 48.61 | 90.64 | 64.70（2.527） | 67.22（3.003） |
| 8 | 72.62 | 112.18 | 73.12（2.505） | 65.73（2.730）、80.93（5.117） |

四、八并发的 MTP3 分别有 6、4 条请求和同并发 AR 分叉。Orthrus 历史 head 两档各有 4 条分叉。两路投机都在第 7 条请求的第 20 个生成位置首次与 AR 分叉。受控档以同并发 AR 输出作为候选参考，参考与 verifier 分叉会改变后续实际接受数。以上保留吞吐和端到端诊断，不作为同输出的 MTP 交叉点。

调度候选让预填尽量保持完整分块。在相同历史 head 下，八并发从 73.12 降到 71.79 tok/s，TTFT P50 从 1451 增到 1609 ms。受控近档从 65.73 到 78.90 tok/s，实际接受由 2.730 变为 4.358，归因不能与实际接受数变化分开。候选保持为实验。在严格追平比较前，需要先对齐连续流的预填形状或目标数值行为。

[AR](validation/pypto-qwen38/tp2-round7-20261205/continuous-24-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/continuous-24-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/continuous-24-orthrus.json)

### 混合前向的 GDN 中间结果诊断

基于 `acac9c0`，先让请求角色通过 PyPTO 的可读写缓冲区传入设备。编译时显式保存 GDN 的 tile load 结果。27 项 CPU 测试和编译通过。复测仍出现无效 greedy logits。固定两条请求的历史位置分别为 127、255，预填请求执行 128 行，验证请求执行 8 行并只保留 3 行。交换两种请求的行顺序，验证块 BF16 logits 最大绝对差仍分别为 23.17 和 26.97，且 KV、GDN 卷积与递推状态均存在差异。

走查发现混合分支计算完 GDN core 后没有运行门控，后续输出投影读取了该分支从未写过的 `gated` 中间缓冲区。补齐门控的候选用同一探针复验，当前部署版仍采用其已有路径。 [补齐前固定状态对照](validation/pypto-qwen38/tp2-round7-20261205/mixed-forward-before-gdn-gate.json)

补齐门控后，在 61 空闲卡 3/4 使用同一个 BF16 TP2 进程，对照独立执行和混合执行。形状仍是首段位置 127/255、128 个预填 token、8 行候选验证、保留 3 行。两种请求行顺序得出相同结论。预填末行及其下一步的全词表 logits、卷积状态、FP32 GDN 状态和 KV 逐位一致。八行验证的最大 logits 绝对差从 23.17／26.97 降至 0.59375，下一步验证请求为 0.125，核对的所有 argmax 一致。验证请求缓存仍有差异，首次出现在 GDN 状态索引 3 和 Full Attention 缓存索引 1。它们都位于第一层 Full Attention 之后，进一步试验分别调用预填和八行验证的原生 Attention 路径，再按各自请求归位。 [状态数据](validation/pypto-qwen38/tp2-round7-20261205/mixed-forward-gdn-gate-state.json) · [候选补丁](validation/pypto-qwen38/tp2-round7-20261205/mixed-forward-gdn-gate.patch)

### 连续补请求的整块预填预算

保留每请求 128 token 的预填上限，把三种方法的全局步预算都设为 1024。在最大活跃数为 8 的配置下，即使整批都有预填，每条请求也能拿到一个完整分块。使用 61 卡 3/4、BF16 TP2、1K 总上下文、同一批 24 条 GSM8K 请求，每条固定输出 64 token。AR 与 MTP3 是原生 `3e5d21c`，Orthrus 使用已部署的 `acac9c0`。三组数据的模型与权重索引、prompt ID、卡对及采样配置一致，所有用例均逐 token 匹配相同并发的 AR。

| 并发 | AR tok/s | MTP3 tok/s | 自然 head tok/s（平均接受） | 近档回放 tok/s（平均接受） |
| --- | ---: | ---: | ---: | ---: |
| 4 | 43.23 | 92.30 | 55.92（2.469） | 81.41（4.732） |
| 8 | 60.67 | 128.07 | 90.53（2.481） | 130.06（4.724） |

八并发在 4.724 档领先 MTP3 1.55%，TTFT P50 为 2203 对 2181 ms，TPOT P95 为 38.88 对 36.03 ms。较高的 6.412 档为 133.02 tok/s。首个实测过线档为 4.724。当前测点不足以给出可靠的最小交叉点。四并发的近档吞吐仍低 11.8%。自然 head 的接受数及吞吐单独保留。本节与此前 256 预算的结果使用不同卡对，不做跨卡对性能归因。 [AR](validation/pypto-qwen38/tp2-round7-20261205/full-prefill-budget-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/full-prefill-budget-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/full-prefill-budget-orthrus.json)

### 混合前向保留原生八行 Attention

每层共用 QKV 投影和目标 KV 写入，预填和验证各自使用已有的因果 Attention，在同一个目标前向写回各自的行。两种行顺序的固定历史实测，预填末行、八行验证和两个恢复后的下一步全词表 logits 逐位相同。预填和验证的卷积、FP32 GDN 与 KV 都一致。用例跨页，验证提交三行。27 项 CPU 测试和实机编译通过。

256 预算下的较宽服务试验显示，八并发自然 head 为 58.39→78.08 tok/s，接受数 2.469→2.461，TPOT P95 为 150.77→75.29 ms。四并发自然 head 为 62.08→59.17 tok/s，接受数 2.466→2.475。高接受回放八并发为 80.86→73.44 tok/s，实际接受 5.111→4.119。该组生成流两种策略均有对 AR 的分叉，固定状态通过尚不足以放开混合前向的默认启用。 [固定状态](validation/pypto-qwen38/tp2-round7-20261205/mixed-verify-attention-state.json) · [服务对照](validation/pypto-qwen38/tp2-round7-20261205/mixed-verify-attention-serving.json) · [代码](validation/pypto-qwen38/tp2-round7-20261205/mixed-verify-attention.patch)

同样在 256 预算，纯调度候选允许每个混合批最多先调度一轮或两轮投机解码，再调度整块预填。八并发自然 head 为 73.71／75.55／62.06 tok/s，TTFT P50 为 1528／2043／4827 ms。四并发自然 head 为 63.09／58.04／55.76 tok/s。原始数据记录每条请求的预填切分和普通解码轮次。 [调度对照](validation/pypto-qwen38/tp2-round7-20261205/scheduler-phase-arbitration.json)

### 四路起草使用现有八请求图

61 卡 3/4、Qwen3.8-27B BF16 TP2、K8 七候选、1K 总上下文、1024 步预算、128 单请求预填上限。服务容量为 8，客户端持续保持 4 并发。24 条 GSM8K 输入长度为 511–896 token，每条生成 64 token。两个候选在同一进程分别用四请求 M32 或八请求 M64 起草，四个额外请求槽禁用历史页及候选产生。目标模型与调度策略相同。

| 工作负载 | M32 tok/s | M64 tok/s | M32 → M64 平均接受数 | M32 → M64 累计起草时间 |
| --- | ---: | ---: | ---: | ---: |
| 四并发受控回放 | 80.48 | 93.42 | 4.735 → 4.729 | 6.769 → 4.164 s |
| 四并发真实历史 head | 55.86 | 61.61 | 2.496 → 2.476 | 8.272 → 5.763 s |
| 八条固定种子混合温度请求，四并发 | 31.35 | 30.66 | 2.182 → 2.182 | 6.718 → 7.045 s |

两种 greedy 模式都与相同并发下的原生 AR 逐 token 一致。受控 M64 档比同卡 MTP3 92.30 tok/s 快 1.21%，TPOT P95 从 75.9 降到 31.4 ms，TTFT P50 从 1293 升到 1320 ms。真实 head 的两档输出一致。固定种子 temperature=1、Top-K8 与 greedy 混跑时，输出及 RNG 一致，M64 本次略慢。部署候选仅对固定 K8、1K、四个 greedy 请求且已编译八请求起草程序的批次选择 M64。 [同进程对照](validation/pypto-qwen38/tp2-round7-20261205/four-request-draft-bucket-ab.json)

在相同的 1024 步预算下，保持原生八行 Attention 的混合前向也通过 4/8 并发端到端逐 token 对照。四／八并发受控吞吐为 80.59→70.17／128.55→111.84 tok/s，真实 head 为 62.03→60.23／89.03→86.25 tok/s。预填期间更多请求进入起草，增加的起草总开销超过了验证合批节省的时间。部署继续采用现有的批类型选择。 [混合模式同卡对照](validation/pypto-qwen38/tp2-round7-20261205/mixed-verify-full-prefill-budget-ab.json)

### 单、双、三并发持续补请求

61 卡 6/7、相同 24 个提示 token 序列、BF16 TP2、1K 总上下文、1024 全局步预算、128 单请求预填上限，按请求完成顺序补位。原生代码为 `3e5d21c`，部署 Orthrus 为 `acac9c0`。全部用例生成 1536 个 token，原生 MTP3、真实 head 和受控回放均逐 token 匹配相同并发的 AR。

| 并发 | AR tok/s | MTP3 tok/s | 自然 head tok/s（平均接受） | 受控近档 tok/s（平均接受） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 18.83 | 47.33 | 33.01（2.485） | 45.88（4.727） |
| 2 | 31.34 | 64.76 | 46.73（2.511） | 68.07（4.690） |
| 3 | 34.25 | 76.88 | 53.54（2.458） | 74.47（4.758） |

三并发较高接受档为 81.81 tok/s、6.338 个，线性插值约 5.28 个。单请求、三请求的近档约慢 3%。三请求近档的预填和普通步合计约 11.43 秒，起草约 4.50 秒，验证约 4.39 秒。这里的吞吐与不同卡对上的四／八并发仅分别判断各自是否越过同卡 MTP3。 [AR](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-refill-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-refill-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-refill-orthrus.json)

四请求起草的独立 FFN 核检查使用 61 卡 5、真实 checkpoint rank 0 的第 0、31、63 层 NZ 参数、每个候选 20 次交错计时。用 256 宽 K tile 替换当前 M32 的 128 宽 tile，三个驻留提交中位数 975.60／979.97／1047.72 µs 变为 974.77／982.85／1045.90 µs。64 物理行的前 32 行也逐位相同，但其单层提交中位数更高。单独 FFN 形状不足以解释四请求端到端的加速，保持已有 FFN。 [实机核对](validation/pypto-qwen38/tp2-round7-20261205/draft-ffn-tiles.json)

四路宽图代码候选 `5e4b696` 通过 27 项 CPU 检查和实机编译。四并发近档、八并发近档、四并发真实 head 和固定种子采样均通过输出检查。原样候选的四并发近档调用 60 次 M64、5 次 M32、1 次 M16，平均接受 4.732 个，吞吐 68.14 tok/s。此轮起草用时 10.276 秒，预填与验证 12.039 秒，后两段接近此前对照。八并发近档 129.11 tok/s。宽图单次过线尚未复现，待同一进程内按两种顺序测量其执行时间。 [原样候选实机结果](validation/pypto-qwen38/tp2-round7-20261205/four-request-draft-exact-release.json)

### 四请求起草首用开销

同一 TP2 进程在 61 卡 3/4 按 M32、M64、M64、M32 顺序跑四并发受控回放。全部输出匹配 AR，平均接受 4.724–4.732。吞吐依次为 80.73、94.06、94.07、97.25 tok/s。四次目标预填和验证分别保持在 8.52–8.55 和 3.46–3.47 秒。M32 的四路调用中位数约 54.1 ms，补齐 M64 约 62.6 ms。第一次尾部双路调用耗时 3.204 秒，之后同图为约 43 ms。真实 head 的首个单路尾部调用也从 3.149 秒降至约 38 ms。应将各起草图的首用准备放入启动过程，现有四路选图继续保留。该报告分别记录首轮用户开销和热态结果。 [逐调用数据](validation/pypto-qwen38/tp2-round7-20261205/four-request-draft-width-stability.json)

### 低并发预填上限调整到 256

在相同的 61 卡 6/7 与请求流上，三种方法都将单请求预填分块由 128 调整到 256，全局预算仍为 1024。全流输出保持逐 token 匹配 AR。

| 并发 | AR tok/s | MTP3 tok/s | 自然 head tok/s（平均接受） | 受控近档 tok/s（平均接受） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 19.70 | 51.51 | 35.10（2.485） | 50.78（4.727） |
| 3 | 36.38 | 88.80 | 59.65（2.501） | 74.81（4.646） |

单并发差距由 3.1% 缩至 1.4%。三并发近档首轮起草累计 7.90 秒，高档含 70 次验证调用，起草累计 3.64 秒。高档在平均接受 6.387 时到 88.14 tok/s。首用准备和预填调度会同时影响端到端结果，单独更改预填长度尚未使三并发过线。 [AR](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-prefill256-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-prefill256-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-prefill256-orthrus.json)

### K8 固定时调整验证候选数

回到每请求 128、全局 1024 的预填预算，61 卡 6/7，同进程测试 5、6、7 个候选。起草始终使用 K8 输入，全部结果匹配原生 AR。表内均为 24 条请求的连续补位，分开记录真实接受数。

| 并发 | 同卡 MTP3 tok/s | 7 候选 tok/s（平均接受） | 6 候选 tok/s（平均接受） | 5 候选 tok/s（平均接受） |
| --- | ---: | ---: | ---: | ---: |
| 1 | 47.33 | 45.97（4.727） | 46.12（4.727） | 46.29（4.727） |
| 3 | 76.88 | 69.44（4.731） | 77.47（4.723） | 80.83（4.720） |

三并发 5 候选较 MTP3 快 5.14%。七候选臂在三并发首次经过尾部小图，起草累计 7.657 秒，六／五候选分别为 4.576／4.642 秒。另测七候选把三路输入填充到 M64，得到 77.59 tok/s，平均接受 4.735。首用差异不宜计为候选数收益；这些受控流的接受长度集中在 4–5，真实 head 截为五候选后需要另测，继续保留用户配置。 [原始对照](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-candidate-width.json)

### 起草图预热

固定 K8 的 512／1024 上下文档在服务就绪前执行一次可用起草图。用零历史的临时槽执行，结束后恢复槽位和投机计数。61 卡 3/4 使用相同已编译源码和权重分别启动两个进程。前一个进程跳过该步骤，后一个在就绪前预热。两臂都直接开始业务流。27 项 CPU 检查通过，greedy 输出逐 token 匹配 AR，固定种子 temperature=1 Top-K8 混跑输出及 RNG 完全一致。

| 并发与请求流 | 冷起草 tok/s | 起草预热 tok/s | TPOT P95 冷 → 热 |
| --- | ---: | ---: | ---: |
| 四并发受控 | 67.67 | 81.40 | 75.37 → 28.91 ms |
| 八并发受控 | 102.31 | 129.91 | 85.41 → 39.73 ms |
| 四并发真实 head | 50.45 | 63.40 | 131.64 → 58.18 ms |
| 四并发混合采样 | 32.29 | 33.11 | 112.72 → 109.66 ms |

四个起草图预热共 12.916 秒，不计入接收请求后的吞吐。冷进程的四路、八路、双路、单路各有一个 3.11–3.20 秒的首次调用。预热后观察到的最大调用时长为 38–71 ms。四并发受控在该进程是第一流，目标预填和普通步共 11.60 秒，早先热态行宽对照为 8.52 秒；这部分单独计时。八并发受控的实际平均接受为 4.707，同卡已热 MTP3 为 128.07 tok/s。总启动时间同时受 JIT 缓存冷热影响，本节只用独立记录的预热区间计算新增开销。 [冷进程](validation/pypto-qwen38/tp2-round7-20261205/draft-bucket-startup-cold.json) · [预热进程](validation/pypto-qwen38/tp2-round7-20261205/draft-bucket-startup-warm.json)

### 低并发预热复验与极短尾部

61 卡 6/7、固定 K8、单请求预填上限 256、全局步预算 1024，复用原生 AR 和 MTP3 的同卡基线。八组均逐 token 匹配 AR。未调整尾部时，热态三并发七候选在 4.636 接受达到 89.25 tok/s，略高于 MTP3 的 88.80。另一组三并发为 88.16 tok/s，两组近档均未触发尾部试验分支。单并发五候选的两组为 51.13／51.28 tok/s，平均接受均为 4.727，距原生 MTP3 51.51 tok/s 为 0.73%／0.45%；两组同样未触发短尾分支。单并发第一流的目标模型仍是冷调用。

只在单条 greedy 请求剩余恰好两个输出 token 时，候选允许直接退到普通 decode。在自然 head 上共触发六次，吞吐 35.26→35.22 tok/s，输出一致。保留已有尾部路由。这 24 条各 64 输出 token 的单请求回放中，五候选的尾部截断使平均接受最高为 4.727。下一轮使用六／七候选和 4／5／6 的接受回放，直接测约 4.79 个接受的工作点。 [低并发原始数据](validation/pypto-qwen38/tp2-round7-20261205/prewarmed-small-concurrency-and-short-tail.json)

### M32 起草的逐行 TP 同步

61 卡 6/7、TP2、K8、1K 总上下文、128 单请求预填上限。在同一 worker 中注册整块同步和逐行同步两张 M32 起草图。两路输入使用同一请求槽位、分页表、GDN 历史和 head。真实请求的 42 行全词表 BF16 draft logits 逐位一致。greedy 生成逐 token 匹配 AR，固定种子 temperature=1 Top-K8 混跑的输出和 RNG 一致。

| 请求流 | 原起草图中位数（ms） | 逐行同步中位数（ms） | 全流原版 → 候选（tok/s） |
| --- | ---: | ---: | ---: |
| 三并发，七候选回放 | 53.32 | 51.85 | 78.25 → 74.05 |
| 三并发，五候选回放 | 53.21 | 51.80 | 76.65 → 80.26 |
| 三并发，真实 head | 53.06 | 51.68 | 53.06 → 53.15 |
| 三并发，混合采样 | 52.94 | 51.41 | 27.69 → 27.88 |
| 四并发，七候选回放 | 54.12 | 52.51 | 96.95 → 97.75 |

四并发两臂都执行 66 次 M32 起草，平均接受 4.725。三并发两种回放的目标预填和普通步分别出现 10.13→11.62、10.90→9.84 秒的波动。起草图每次约减少 1.4–1.6 ms，三并发全流还取决于请求补位。四并发数据用于同卡优化前后归因，AR 输出基准是另一对 A2 上相同模型和 token 流，表中没有使用它的吞吐。 [实机记录](validation/pypto-qwen38/tp2-round7-20261205/compact-four-draft-row-reduction.json)

CPU 上将已有 64 行 NumPy 贪心归并扩到 16／32 行，仍校验有效位、词表分片、无效填充和异常值。每个形状 480 次交错计时，计算结果逐条相同。16 行七个有效候选从 196.08 降到 181.49 µs，32 行 21／28 个有效候选从 259.19／273.00 降到 193.81／199.65 µs。64 行已使用该路径，只作参照。28 项服务 CPU 测试通过。发布候选将这项主机侧改动与 1K K8 的 M32 起草逐行同步一起做原样服务复验。 [CPU 对照](validation/pypto-qwen38/tp2-round7-20261205/small-draft-packed-decisions-cpu.json)

### 五至七并发持续补请求

61 卡 3/4、BF16 TP2、同一模型和 24 条 GSM8K，输入 511–896 token，各输出 64 token。三种方法均采用 1K 总上下文、128 预填上限、1024 全局步预算、8 活跃槽。原生 AR 与 MTP3 使用上游 `3e5d21c`，Orthrus 使用部署预热代码 `6e7a461`、K8 七候选。三种方法都在计时前预热目标；Orthrus 在服务就绪前还初始化各起草图。原生 MTP3、真实 head 和两档受控回放在三个并发档的全部输出均逐 token 匹配各自的 AR。

| 并发 | AR tok/s | MTP3 tok/s | Orthrus 近档 tok/s（平均接受） | Orthrus 高档 tok/s（平均接受） | 自然 head tok/s（平均接受） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 45.91 | 101.40 | 102.93（4.724） | 105.85（6.364） | 70.81（2.430） |
| 6 | 49.12 | 109.46 | 114.21（4.728） | 115.22（6.381） | 78.41（2.454） |
| 7 | 54.32 | 112.53 | 115.20（4.713） | 119.58（6.397） | 82.68（2.461） |

近档增长 1.50%／4.34%／2.38%，均是实测过线点。MTP3 的 TTFT P50 为 1261／1561／1628 ms，Orthrus 近档为 1491／1737／1955 ms。TPOT P95 为 35.72／42.66／42.04 ms，近档为 32.57／34.12／37.87 ms。三档自然 head 的实际接受率和吞吐见表，当前不足以超过 MTP3。 [AR](validation/pypto-qwen38/tp2-round7-20261205/middle-concurrency-refill-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/middle-concurrency-refill-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/middle-concurrency-refill-orthrus.json)

原样候选 `76c6d05` 在独立的 61 卡 2/5 通过服务复验。28 项 CPU 测试通过。四并发受控、三并发真实 head、八并发受控均逐 token 匹配对应 AR 参考，四并发混合采样的 token 与 RNG 和旧版一致。此轮用于验证实际部署代码，所有端到端吞吐均按实际调用记录。AR 参考来自同型号的其他卡对，只用于比对输出，也没有用其他卡对的 MTP3 吞吐计算收益。 [发布复验](validation/pypto-qwen38/tp2-round7-20261205/compact-draft-production-smoke.json)

### 批量分页 Attention 的整网对照

在部署版草稿中重新接入批量分页 Attention，并保留同进程的逐请求 Attention 对照。61 卡 3/4、TP2、1K、K8 七候选、128 预填上限。真实六请求起草现场的 84 行 BF16 全词表 logits 逐位一致。两路所有 greedy 用例匹配 AR，六并发混合采样的 token 和 RNG 完全一致。表内是实测的 M64 调用中位数和完整流吞吐。

| 并发 | 起草（ms） | 受控全流（tok/s） |
| --- | ---: | ---: |
| 5 | 64.54 → 63.44 | 101.66 → 102.65 |
| 6 | 65.24 → 64.24 | 114.59 → 114.82 |
| 7 | 67.14 → 65.84 | 114.70 → 115.01 |
| 8 | 68.20 → 67.80 | 124.61 → 120.43 |

八并发两臂目标预填和普通步耗时 7.83→8.32 秒，远大于起草图时延差，保留现用部署路径。这一轮表内两臂未包含新的分组 TP 归约。 [整网 A/B](validation/pypto-qwen38/tp2-round7-20261205/wide-draft-paged-attention-serving-ab.json)

### 单请求整段预填

61 卡 6/7、TP2、1K 总上下文、1024 全局步预算、单请求预填上限 1024。同一批提示的 AR 为 20.02 tok/s，原生 MTP3 为 56.83 tok/s。所有 greedy 流逐 token 匹配 AR。保持 K8 物理块，七候选在平均接受 4.727／4.849／6.000 时分别为 55.16／55.89／64.00 tok/s，六候选在 4.849 时为 56.20 tok/s。用七候选的 4.849 和 6.000 档线性插值，交叉约为 4.98；只有 6.000 档实测过线。最后一个输出 token 走普通步时不记入起草轮次，实际平均接受由验证计数计算。真实 head 在 2.485 时为 37.23 tok/s。 [AR](validation/pypto-qwen38/tp2-round7-20261205/single-unchunked-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/single-unchunked-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/single-unchunked-orthrus.json)

同卡恢复每请求 256 token 的预填上限。实际平均接受 4.849 时，六／七候选分别达到 51.494／50.723 tok/s，对照原生 MTP3 为 51.511 tok/s。两组输出逐 token 匹配 AR。六候选与 MTP3 相差约 0.03%，记录为持平附近的实测点。按末尾普通步的实际计数重新校准后，后续单请求回放采用 4.793 档。 [256 预填实测](validation/pypto-qwen38/tp2-round7-20261205/single-prefill256-edge.json)

### M64 起草分组 TP 同步

复用原生 Qwen 每组独立的 TP 同步方式。M64 由 32 组各负责两行，保留草稿原有的 FP32 汇总、BF16 舍入和残差顺序。原型先补齐编译器需要解析的未启用分支，再移除各组已清理同步信号后误用的旧整块等待。修复后在 61 卡 3/4 同一进程完成对照。固定历史状态下 84 行全词表 BF16 logits 逐位一致，全部 greedy 输出逐 token 匹配 AR，六并发混合采样的输出及 RNG 一致。

| 并发 | M64 起草单轮中位数（ms） | 回放整流（tok/s） |
| --- | ---: | ---: |
| 5 | 64.22 → 62.03 | 100.57 → 103.05 |
| 6 | 65.28 → 63.18 | 114.61 → 115.35 |
| 7 | 67.11 → 65.55 | 113.99 → 112.10 |
| 8 | 68.30 → 66.18 | 130.07 → 130.82 |

八并发两臂平均接受均为 4.713，目标预填预算和请求流相同。七并发回放和真实 head 的目标预填及普通步耗时分别多 0.35／0.75 秒，起草单轮仍缩短。原样发布候选限于已测的 1K K8 M64 档，待服务复验后发布。 [完整实机 A/B](validation/pypto-qwen38/tp2-round7-20261205/wide-draft-grouped-tp-serving-ab.json)

部署候选 `554511e` 在 61 卡 3/4 原样复验通过。28 项 CPU 检查通过，五、七、八并发的三个 greedy 流逐 token 匹配各自的 AR，六并发混合采样的输出和随机数状态与旧版相同。候选已发布到并发部署分支。 [发布复验](validation/pypto-qwen38/tp2-round7-20261205/wide-draft-grouped-production-smoke.json)

### 单请求接受 4.793 的直接测点

61 卡 6/7、BF16 TP2、总上下文 1K、每请求预填上限 256、全局步预算 1024。原生 MTP3 `3e5d21c` 在相同的 24 条请求流上达到 51.511 tok/s。Orthrus 保持 K8，回放使用六候选，实际接受 1251 个 token、经历 261 个投机轮次。现行单请求预填在这一测点为 51.842 tok/s，领先 MTP3 0.64%。所有 greedy 输出逐 token 一致。尝试将原生宽预填也应用于单请求，同一进程得到 51.329 tok/s，真实 head 为 35.186 对现行路径 35.363 tok/s。保留现行预填调度。0.64% 是该卡对和这组请求上的单个测点。 [原始对照](validation/pypto-qwen38/tp2-round7-20261205/single-4793-native-prefill-ab.json)

单、双路起草也测试了仅从通信窗口读取对端 TP 贡献、本地直接复用当前结果的实现。全词表对照、greedy 与种子采样结果一致。单请求受控回放为 46.35→45.56 tok/s，双并发为 69.00→68.98 tok/s，单请求真实 head 为 32.66→32.88 tok/s。收益随负载变化，现行 TP 路径继续用于该尺寸。 [原始对照](validation/pypto-qwen38/tp2-round7-20261205/solo-draft-peer-load-ab.json)

### 1–8 并发受控接受过线测点

每行使用同一对 A2、BF16 TP2、1024 总上下文、同一批请求和 greedy 配置。基线均为上游原生 MTP3 `3e5d21c`。保留 Orthrus 起草及验证前向，固定接受长度回放用于测性能边界。各行的预填设置和候选数在其原始记录里。平均接受数只计草稿 token，不计 verifier 补发 token。

| 活跃请求 | 实测平均接受数 | Orthrus tok/s | MTP3 tok/s | 实测来源 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 4.793 | 51.84 | 51.51 | [单请求](validation/pypto-qwen38/tp2-round7-20261205/single-4793-native-prefill-ab.json) |
| 2 | 4.690 | 68.07 | 64.76 | [双请求](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-refill-orthrus.json) |
| 3 | 4.720 | 80.83 | 76.88 | [候选数对照](validation/pypto-qwen38/tp2-round7-20261205/small-concurrency-candidate-width.json) |
| 4 | 4.724 | 97.25 | 92.30 | [四路热态](validation/pypto-qwen38/tp2-round7-20261205/four-request-draft-width-stability.json) |
| 5 | 4.724 | 102.93 | 101.40 | [五至七路](validation/pypto-qwen38/tp2-round7-20261205/middle-concurrency-refill-orthrus.json) |
| 6 | 4.728 | 114.21 | 109.46 | [五至七路](validation/pypto-qwen38/tp2-round7-20261205/middle-concurrency-refill-orthrus.json) |
| 7 | 4.713 | 115.20 | 112.53 | [五至七路](validation/pypto-qwen38/tp2-round7-20261205/middle-concurrency-refill-orthrus.json) |
| 8 | 4.724 | 130.06 | 128.07 | [八路整块预算](validation/pypto-qwen38/tp2-round7-20261205/full-prefill-budget-orthrus.json) |

这些是逐项测得的过线点，最低交叉点与真实 head 吞吐见各档实测。当前历史 head 的自然接受数普遍约 2.4。单请求的 0.64% 余量和高并发预填调度造成的波动需要结合时延数据一起解读。

### 32 活跃槽的原生基线与验收状态

61 卡 3/4，BF16 TP2、1K 总上下文、32 单请求预填上限、1024 步预算。9、16、24、32 四档均达到设定的活跃数，每档额外提交八条请求，每条固定输出 40 token。原生 MTP3 整流逐 token 匹配原生 AR。

| 并发 | AR tok/s | MTP3 tok/s | 实测复用槽次数 |
| ---: | ---: | ---: | ---: |
| 9 | 67.42 | 92.58 | 8 |
| 16 | 81.45 | 110.19 | 8 |
| 24 | 87.67 | 121.22 | 8 |
| 32 | 98.55 | 129.85 | 8 |

扩容候选按当前验证组的行号存储 GDN 回滚快照，已提交状态使用请求槽号。K8 的回滚缓冲保持每卡约 4.62 GiB。29 项 CPU 检查和 11 个 PyPTO 程序编译通过。首轮实机预热出现八路不等宽验证超时。40 个有效位置进入 M48 时在原生分组 TP 和普通 TP 路径均复现，改用 M64 越过前四组，之后遇到另一组 M16 短尾超时。32 槽候选仍在诊断，部署分支继续使用已完成实机验收的八路版本。 [AR](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-native-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-native-mtp3.json)

在固定历史的独立检查中，物理槽 31 和 30 分别映射到验证行 0 和 1，位置 255 跨过 KV 页边界。四行验证保留 1／3 行，八行验证保留 1／7 行。两种宽度下两个槽的 KV、卷积状态、FP32 GDN 状态和下一次全词表 logits 都与逐 token 基准逐位一致。连续整流仍有设备调度超时，关闭通信窗口持久化后也复现。后续试验固定每种请求组的设备验证形状，以覆盖候选数随请求结束而变化的情况。 [槽位与回滚记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-high-slot-rollback.json)

9 路的双请求验证组诊断完成了 17 条请求，实际最高活跃数为 9，复用槽 8 次。真实 head 为 45.08 tok/s、平均接受 2.143 个，回放为 64.19 tok/s、平均接受 4.714 个。两个请求流的 greedy 输出分别与 9 路原生 AR 逐 token 相同。同卡原生 MTP3 为 92.58 tok/s。该诊断使用常规目标投影和独立回滚，仅建立 9 路功能基准。进入 16 路时仍有设备调度超时。较宽路径在另一对 6/7 卡复现了相同的四请求短尾输入和 M32 调度超时。 [9 路完成样本](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-micro2-c9.json)

### 32 活跃槽的等长验证通过实机验收

K8 候选 `5fcc87b` 在同两张 A2 完成 9、16、24、32 路连续补请求。验证器用等长因果输入执行，主机只核对真实候选，回滚后只提交接受的前缀。各档真实 head 和受控回放的全部输出逐 token 匹配原生 AR，每档复用了 8 个槽。30、31 号槽跨页的卷积、FP32 GDN、KV 和下一步全词表 logits 逐位一致。32 路混跑完成 36 个请求，18 个采用固定种子 temperature=1 Top-K8，另外 18 个为 greedy；四个槽在生成中复用。

| 并发 | MTP3 tok/s | Orthrus 真实 head tok/s（平均接受） | Orthrus 回放 tok/s（平均接受） | 回放相对 MTP3 |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 92.58 | 70.25（2.151） | 89.50（4.714） | -3.33% |
| 16 | 110.19 | 80.54（2.142） | 107.50（4.755） | -2.44% |
| 24 | 121.22 | 86.14（2.203） | 113.03（4.782） | -6.76% |
| 32 | 129.85 | 87.91（2.149） | 115.42（4.724） | -11.11% |

32 路回放的目标预填与普通解码共 9.28 秒，验证器 2.15 秒，起草 2.14 秒，独立回滚 0.08 秒。普通目标调用是主要耗时。将同一步的小预填和解码拆成两次调用，得到 113.29 tok/s，平均接受 4.638，未采用此分流方案。 [Orthrus 完整记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-orthrus-uniform.json)

上下文边界补测使用 1016 个输入加 8 个输出 token。Greedy 输出逐 token 与普通目标路径相同，固定种子混合采样的输出及 RNG 状态一致。32 路同卡回放复测为 117.11 tok/s、平均接受 4.759 个。普通目标调用累计 9.216 秒，其中纯预填 5.958 秒、预填与解码混合 3.071 秒、纯普通解码 0.187 秒。验证器累计 2.095 秒。尝试推迟一轮混合预填后为 116.22 tok/s、平均接受 4.763 个，部署继续采用既有调度。该次结束后的状态探针原先假定空槽按数字顺序分配，后续已按实际槽号取样。 [边界与分阶段计时](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-context-and-phase-profile.json)

独立复验曾在大池的投机采样路径触发设备错误。因此发布版本 `eda9e16` 在配置超过八个请求槽时将随机采样交给普通目标解码，greedy 请求继续使用 Orthrus。31 项 CPU 检查与实机复测通过。32 个活跃请求连续执行 36 条混合请求并复用 4 个槽，共执行 16 次投机验证，逐请求输出和固定种子的 RNG 状态与普通目标对照一致。按真实物理槽选取 31 和 30 后，四行和八行跨页回滚检查继续逐位通过。 [发布版混合路由复验](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-published-mixed-routing.json)

### 扩大预填预算后的 9–32 路实测

61 卡 6/7，BF16 TP2、1K 总上下文、64 单请求预填上限、2048 单步预算。AR 和 MTP3 基于原生 `3e5d21c`，Orthrus 使用部署候选 `874444f`。每档额外补入八条请求，每条固定输出 40 token。表中全部 greedy 流已完成，原生 MTP3、Orthrus 真实 head 及受控回放输出分别与对应 AR 流逐 token 相同。Orthrus 原始记录的总完成标志为 false，原因是 greedy 流结束后的旧探针将空槽分配顺序写死，导致探针断言失败。该记录只用于 greedy 比较，独立的混合采样与回滚检查见上一节。

| 并发 | AR tok/s | MTP3 tok/s | Orthrus 真实 head tok/s | Orthrus 回放 tok/s（平均接受） | 回放相对 MTP3 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 79.59 | 118.34 | 82.05 | 114.56（4.462） | -3.19% |
| 16 | 90.33 | 144.19 | 92.24 | 132.65（4.556） | -8.00% |
| 24 | 108.52 | 157.57 | 100.36 | 136.86（4.532） | -13.14% |
| 32 | 123.64 | 192.31 | 107.48 | 145.65（4.484） | -24.26% |

32 路回放总耗时 10.985 秒。普通目标调用耗时 6.034 秒，其中纯预填 3.788 秒、混合预填与解码 2.247 秒。另有起草 2.340 秒、验证 2.312 秒、独立回滚 0.093 秒。原生 MTP3 总耗时 8.320 秒，单独归类为普通目标调用的部分为 3.187 秒。MTP3 能在混合步加入需要验证的请求，相关耗时归入原生验证路径。进一步优化应该先缩小混合步的重复目标前向和起草组调用开销。两套预填预算分别实测，不跨卡对计算收益。 [AR](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-prefill64-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-prefill64-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-prefill64-orthrus.json)

### 16 路合并起草

将原来两次八路 M64 起草合成一次 M128 前向，复用原生 M128 投影与 FFN，并将每组 TP 归约后的残差和归一化按行写回。短路径继续使用小批入口，验证和 GDN 回滚的单组容量维持八路。

61 卡 3/4，BF16 TP2、K8、每条七个候选、总上下文 1024。16 条请求的真实历史长度为 127、255、383、511、639、767、895、991，各长度两条。热态交替计时八轮，两次 M64 和一次 M128 的中位数分别为 133.74 和 93.72 ms，减少 29.9%。112 行、每行 248320 个 BF16 logits 逐位一致，候选 token 全同。该测试按同一历史输入反复执行起草，记录的收益是单轮起草耗时。服务路径的吞吐需要包含预填、验证与连续补请求后另测。 [原始计时与精度](validation/pypto-qwen38/tp2-round7-20261205/draft-16-single-call-ab.json)

### 16 路起草的连续请求流对照

61 卡 3/4、BF16 TP2、总上下文 1024、单请求预填上限 32、单步预算 1024。使用相同的真实 head 和原生 AR 参考。每档活跃数达到目标并额外补八条请求，每条生成 40 token。回放和真实 head 均逐 token 匹配 AR。MTP3 列来自该卡对、相同请求和配置的原生 `3e5d21c`。

| 并发 | 八路起草回放 tok/s | 十六路起草回放 tok/s（平均接受） | MTP3 tok/s | TPOT P95（ms） |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 105.12 | 108.17（4.769） | 110.19 | 67.47 → 61.11 |
| 24 | 112.47 | 115.56（4.782） | 121.22 | 90.02 → 83.56 |
| 32 | 115.83 | 122.03（4.808） | 129.85 | 116.47 → 106.77 |

16、24 路的两臂平均接受数相同。32 路由于调度交错，八路起草臂平均接受 4.739，十六路为 4.808。32 路累计起草从 2.113 秒降到 1.577 秒，总吞吐差同时含接受数变化。真实 head 的接受数为约 2.14／2.19／2.14，吞吐为 84.09／86.36／93.51 tok/s。此轮宽起草版本通过 31 项 CPU 检查。高编号槽跨页的卷积、GDN、KV 和下一步 logits 仍逐位相同。32 路混合请求共 36 条，禁用大池的投机采样，所有输出和随机数状态等于已对照普通目标解码的发布版。 [整流原始记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-wide-draft-serving-ab.json)

混合目标原型 `25b6048` 在 61 卡 6/7 成功生成设备代码，但关闭混合路由的对照臂已在首个输出 token 与 AR 失配，吞吐无效。该候选没有进入部署分支。 [对照臂失败记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-mixed-target-control-mismatch.json)

### 混合目标复验与更宽的验证组

混合目标原型 `bb47d18` 恢复普通 GDN 路径的计算作用域后，在 61 卡 3/4、32 单请求预填上限的两条 32 路回放均逐 token 匹配 AR。普通路径为 116.11 tok/s（接受 4.763），混合原型为 109.11 tok/s（接受 4.597）。混合原型的普通目标耗时从 9.329 降到 4.970 秒，同时验证总耗时从 2.083 增到 6.693 秒，其中混合验证占 5.199 秒。随后真实 head 的测试触发设备错误 507018，未得到有效样本。结果支持保留现行混合调度。 [原始数据](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-mixed-target-retry.json) · [原型补丁](validation/pypto-qwen38/tp2-round7-20261205/mixed-target-32.patch)

16 路验证原型在 61 卡 6/7 的相同 64 预填上限、2048 步预算下，用相同 M128 起草和相同已分配的快照存储，对比 8 路和 16 路验证。32 路回放的两臂平均接受同为 4.522，验证调用 35→21 次，累计验证 2.304→2.095 秒，整流 155.02→158.76 tok/s（+2.41%），TPOT P95 104.90→97.76 ms。同卡原生 MTP3 为 192.31 tok/s。16 路回放为 135.84→140.57 tok/s，接受数随调度从 4.485 变到 4.556。所有回放与真实 head 的 greedy 输出匹配 AR，对 30、31 号槽的独立跨页状态检查和混合采样冒烟也完成。更大的验证组每卡增加约 4.62 GiB 快照，部署版维持八路验证。 [原始数据](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-wide-verify-serving-ab.json) · [原型补丁](validation/pypto-qwen38/tp2-round7-20261205/wide-verifier-16.patch)

### 发布版的高并发接受数扫描

发布版 `491865c`，61 卡 3/4，TP2、1024 总上下文、32 预填上限、1024 步预算。每档持续补入八个请求，每条生成 40 token。下表括号内为实际平均接受数，所有回放仍做真实起草和验证，在起草后覆盖候选 ID 来控制接受长度。12 个测点全部与同卡 AR 逐 token 一致。

| 并发 | 低档 tok/s（接受） | 中档 tok/s（接受） | 高档 tok/s（接受） | MTP3 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 9 | 88.77（4.695） | 94.22（5.098） | 90.25（5.580） | 92.58 |
| 16 | 109.20（4.795） | 114.83（5.063） | 113.26（5.653） | 110.19 |
| 24 | 115.61（4.766） | 118.98（5.104） | 120.06（5.673） | 121.22 |
| 32 | 122.69（4.788） | 125.80（5.150） | 126.78（5.688） | 129.85 |

9、16 路有实测过线点，24、32 路在这三档仍低于 MTP3。9 路中档到高档，起草耗时从 1.031 降至 0.912 秒，普通混合步由 1.306 增至 2.734 秒。请求完成与补位的时序随接受长度变化，因此单个接受数测点不能视为跨流量的稳定阈值。 [完整测点](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-wide-draft-crossover.json)

在 M128 验证中同时试用原生分组 TP 与更宽的投影分支，候选 `b9730d0` 的关闭分组对照臂已失配，无法据此判定分组 TP 的性能。该候选不进入部署分支。 [失配记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-grouped-verifier-control-mismatch.json)

在已通过精度检查的 `45ca96b` 设备图上，只切换完整 M128 验证批的分组 TP 路径。两档回放逐 token 匹配原生 AR，两路各有 7／14 次分组调用。16 路为 126.19→139.34 tok/s，平均接受 4.485→4.521，控制臂的验证耗时 2.066 秒高于上一轮同形状的 1.281 秒，不能将全部吞吐差归因于分组 TP。32 路为 159.19→160.06 tok/s，平均接受 4.522→4.518，验证 2.088→2.026 秒。该优化仍依赖更大的快照和 16 路验证，对 32 路整流的边际收益为 0.55%，部署维持八路验证。 [TP-only 对照](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-wide-verify-tp-only.json)

### 32 路、每条输出 128 token

61 卡 3/4，TP2、K8、相同 1024 总上下文、32 预填上限和 1024 步预算。32 条活跃请求加八条连续补入，每条生成 128 token，共 5120 token。原生 `3e5d21c` 和发布版 `491865c` 的 40 条请求输出逐 token 相同。

| 模式 | 平均接受 | 吞吐（tok/s） | TTFT P50（ms） | TPOT P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| 原生 AR | — | 187.20 | 8338 | 83.73 |
| 原生 MTP3 | — | 314.64 | 7267 | 43.75 |
| Orthrus，历史真实 head | 2.519 | 157.35 | 6292 | 147.95 |
| Orthrus，受控回放 | 4.854 | 231.39 | 6076 | 87.27 |

Orthrus 回放比 MTP3 慢 26.46%。其普通目标步骤 9.174 秒，其中混合预填与普通解码 3.412 秒；验证 6.964 秒、起草 5.355 秒、独立回滚 0.264 秒。MTP3 的整流约 16.27 秒，单独记录的普通目标步骤 5.964 秒，混合目标工作也存在于其融合验证路径。Orthrus 首次启动后在八 token 的 32 路预热期间触发 507018，随后同代码、同卡的带预热追踪复验完成。故障根因仍未确认。本表来自完整且通过输出检查的复验。 [AR](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-128-output-ar.json) · [MTP3](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-128-output-mtp3.json) · [Orthrus](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-128-output-orthrus.json)

仅跳过尚未完成的纯预填步骤的词表投影，候选 `647193a` 在 61 卡 6/7、同卡 cap64 配置对比实际接受数一致的两臂。16 路为 138.59→138.87 tok/s，纯预填 2.722→2.708 秒。32 路为 155.13→155.39 tok/s，纯预填 3.873→3.851 秒。所有 greedy 请求匹配 AR。整流改变量不超过 0.21%，保留发布版模型图。 [原始对照](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-skip-partial-prefill-vocab.json)

### 起草批宽与 1K 真实历史形状

61 卡 3/4、BF16 TP2、固定 K8，每条七个候选、总上下文 1024。起草读取已经提交的真实 Qwen3.8-27B 历史，历史长度覆盖 127–991，包括多个 KV 页边界。M256 用原生配对投影、Gate/Up 和 Down 路径在同一次起草时共用权重读取。窄批与宽批在同一进程中反复交错执行六次，表内为中位数。每个测点的 248320 词表 BF16 logits 和候选 token 逐位一致。

| 活跃请求 | 拆批方式 | 合并容量 | 拆批 ms | 合并 ms |
| ---: | --- | ---: | ---: | ---: |
| 9 | 8+1 | 16 | 107.47 | 85.13 |
| 12 | 8+4 | 16 | 124.00 | 89.66 |
| 15 | 8+7 | 16 | 135.57 | 93.96 |
| 16 | 8+8 | 16 | 133.97 | 93.82 |
| 20 | 16+4 | 32 | 146.86 | 139.61 |
| 24 | 16+8 | 32 | 162.03 | 145.73 |
| 28 | 16+8+4 | 32 | 213.87 | 151.32 |
| 32 | 16+16 | 32 | 189.99 | 159.00 |

服务候选据此在 9–16 条可起草请求上选择 M128，20 条及以上选择 M256，17–19 条使用先前的分组。这组数据只计起草，整流发布要等同卡对照。 [原始计时与精度](validation/pypto-qwen38/tp2-round7-20261205/draft-wide-packed-live-sweep.json)

### 大并发池的上下文尾部路由

同一批的三个请求分别在位置 1017（greedy，上下文尾部）、255（greedy，正常投机）和 511（固定种子 temperature=1、Top-K8）。在 61 卡 6/7 上使用 TP2、32 个请求槽、总上下文 1024。正常请求进行了一次投机验证，两条普通目标请求合批，所有结果按原请求顺序返回。三条输出、提交的 KV 长度 1018／256／512 和随机请求的生成器状态都与普通解码对照精确一致。31 项 CPU 测试通过，部署提交为 `6f08dd5`。 [实机记录](validation/pypto-qwen38/tp2-round7-20261205/context-tail-ordinary-routing.json)

### 32 预填上限下扩大验证组

同为 61 卡 3/4、BF16 TP2、K8、1024 总上下文，预填上限 32、步预算 1024，以同一扩容程序做 8／16 请求验证组对照。四档均补八条，每条输出 40 token，两臂逐 token 匹配原生 AR。9 路的宽组同时合并了 9 条的起草，因而该行包含两项调度变化。

| 活跃请求 | 8 路验证 tok/s（接受） | 16 路验证 tok/s（接受） | 原生 MTP3 tok/s |
| ---: | ---: | ---: | ---: |
| 9 | 89.11（4.695） | 91.71（4.714） | 92.58 |
| 16 | 109.46（4.776） | 110.27（4.781） | 110.19 |
| 24 | 114.87（4.766） | 116.19（4.766） | 121.22 |
| 32 | 122.74（4.788） | 124.39（4.788） | 129.85 |

16 路的宽验证仅领先约 0.08%，记录为接近持平的单个测点。32 路累计验证耗时 2.017→1.854 秒，整流 +1.34%，接受数相同。考虑额外约 4.62 GiB/卡的回滚存储，部署暂保留八路验证。 [完整原始记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-wide-verify-cap32.json)

在同卡 128-token 输出流的 4.854 接受回放中，当前版本与 MTP3 的总时间差为 5.854 秒，起草累计 5.355 秒。固定其他阶段时，即使把起草时间压到零也仍相差约 0.50 秒。因此该长流的交叉目标同时依赖减少普通目标和验证阶段耗时。这个计算只用于划定优化方向，实际调度与接受长度可改变各阶段耗时。

### 宽起草整流复验

61 卡 3/4，固定 K8，32 单请求预填上限和 1024 步预算。以下同进程对照保持八请求的验证组和快照布局，只切换起草分组。所有生成流逐 token 匹配同卡原生 AR。两个物理高编号槽的跨页状态与下一行 logits 按位一致，32 路混合流的生成 token 和随机数状态也与已验收的发布版一致。

| 并发／每条输出 | 旧分组 tok/s（实际接受） | 宽起草 tok/s（实际接受） |
| ---: | ---: | ---: |
| 9／40 | 89.73（4.705） | 90.78（4.705） |
| 16／40 | 109.13（4.776） | 109.43（4.795） |
| 24／40 | 114.51（4.766） | 116.60（4.766） |
| 32／40 | 121.55（4.788） | 123.46（4.800） |
| 32／128 | 229.93（4.858） | 235.79（4.855） |

32 路 128-token 流累计起草为 5.383→4.758 秒，TPOT P95 为 88.29→83.20 ms。宽起草的 235.79 tok/s 仍低于同卡原生 MTP3 的 314.64 tok/s。宽组累计普通目标调用 9.244 秒，其中混合步占 3.461 秒，验证目标调用另占 7.006 秒。在同一输出流中两者相差约 5.44 秒，超过宽组全部起草耗时约 0.68 秒。在固定其余成本的计算下，继续优化目标混合步和验证路径是该档过线的必要条件。32 路 40-token 真实 head 接受约 2.156，吞吐 93.91 tok/s。首轮 cap32 试验在 32 路旧分组对照阶段报 507018，未取得该测点。加设备调用记录后的复验完整通过。 [完整复验](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-draft-compaction-cap32.json)

61 卡 6/7 的 64 预填上限对应两个早期程序均通过 9／16／24／32 路受控回放，32 路为 153.18→155.62 tok/s。真实 head 在第 5 条请求的第 25 个输出产生分叉，AR token 为 10583，该组为 1324。候选仍在精度验收，部署分支未合入宽起草。 [64 预填上限原始记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-draft-compaction-cap64-first.json) · [候选补丁](validation/pypto-qwen38/tp2-round7-20261205/draft-wide-m256-prototype.patch)

复验使用原样的联合候选 `77ef7a3`、61 卡 6/7、预填上限 64。32 路真实 head 的原分组和宽分组都匹配原生 AR。第 5 条请求第 25 个输出的相同 token 前缀上，两路使用同样的 `B8×8` 验证布局，10583 和 1324 的 BF16 分数均为 26.0、25.875。关掉起草和验证，直接使用同一运行时的 `B32×1` 普通目标步后，两个分数均为 25.875，按较小 token ID 的平分规则选择 1324，复现首轮分叉。由此确认目标路径可以独立出现相同分叉，历史状态与布局各自贡献的差异仍未隔离。宽起草启用范围收敛到已验证的 32-token 预填档，64-token 档继续使用现行起草分组。 [同前缀诊断](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-draft-precision-probe.json) · [诊断代码](validation/pypto-qwen38/tp2-round7-20261205/first-prefix-target-probe.py)

在 6/7 卡补做固定历史对照，使用同一已知前缀独立构造相同缓存，比较一请求逐 token、32 请求逐 token、一请求八行验证、八请求八行验证。四种布局在该位置的全词表 logits 逐位一致，两个近似平分 token 都是 25.875。处理前三行并提交后，卷积和 FP32 GDN 状态也逐位一致。这组样本表明单独改变最后一次调用的 batch 或 query 宽度不足以造成此次分叉，后续复现需要按原请求流追踪到该位置前的状态形成过程。 [固定历史输出](validation/pypto-qwen38/tp2-round7-20261205/frozen-prefix-target-layouts.json) · [探针](validation/pypto-qwen38/tp2-round7-20261205/frozen-prefix-target-layouts.py)

发布验收使用 61 空闲 0/1 卡，BF16 TP2、K8、1K、预填上限 32。9／16／24／32 路短回放、32 路真实 head 和 32 路 128-token 回放的全部 greedy 输出逐 token 匹配 3/4 卡保存的 AR 输出。30／31 号槽的跨页 KV、卷积、GDN 及下一步 logits 逐位通过。另用本卡对的普通目标步验证 36 条混合请求和上下文尾部，输出与固定种子 RNG 状态一致。这一轮仅用于正确性验收。部署提交 `8e343a0` 在此档的执行逻辑与实测的 `d22786f` 相同，另外保留其他配置原有的无候选尾批形状，并补充回归检查。32 项 CPU 检查通过。 [发布正确性原始记录](validation/pypto-qwen38/tp2-round7-20261205/continuous-32-draft-compaction-production-parity.json)

### 32 路长输出的调度与验证台架

在 61 卡 0/1 上复用同一进程，K8、TP2 BF16、1024 上下文、单请求预填上限 32、步预算 1024。32 条并发加八条补入，每条输出 128 token，受控回放逐 token 匹配同一 AR 输出。中间三项仅改变调度，目标图与 draft head 相同。

| 调度 | tok/s | 平均接受 | TTFT P50 ms | TPOT P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 基线，首次 | 238.16 | 4.860 | 6298 | 82.8 |
| 混合时优先预填，最多连续两步 | 235.81 | 4.753 | 6275 | 86.2 |
| 临近结束时优先验证 | 237.37 | 4.802 | 6059 | 82.0 |
| 将所有混合步改为仅预填 | 236.85 | 4.773 | 6110 | 84.7 |
| 基线，结束时 | 239.52 | 4.854 | 6108 | 81.5 |

首轮基线的 13 个混合步共用 3.660 秒，其中最重的两个混合步分别有 971 个预填位置和 1 个解码位置、776 个预填位置和 4 个解码位置。只预填的候选消除了混合调用，但普通目标调用合计只从 9.198 降到 8.955 秒，验证组从 106 增到 110 次，整流未提速。结果保留发布版调度。 [形状与计时](validation/pypto-qwen38/tp2-round7-20261205/long-flow-orthrus-phase-profile.json) · [采集脚本](validation/pypto-qwen38/tp2-round7-20261205/long-flow-phase-profile.py)

独立验证器台架在 61 卡 2 上使用真实 27B 的 TP rank 1 BF16 词表权重，64 行投影、每 rank 124160 词。旧方案先投影并写出 logits，再读取选词。融合方案在 64 行 Cube 投影后，每次归约 32 行，仍保留完整 BF16 logits。直接归约 64 行会使用 198720 字节，超过 A2 的 188416 字节限制。分为两段后五档有效行数均编译通过，BF16 logits 和选词记录逐位一致，也覆盖零分并列、NaN 及 Inf。有效行数 64 时，12 个交错驻留测量的中位数为 3.718 ms（原始）、3.300 ms（只流水投影）、2.333 ms（融合）。 [计时与精度](validation/pypto-qwen38/tp2-round7-20261205/target-m64-vocab-three-way.json) · [编译边界](validation/pypto-qwen38/tp2-round7-20261205/target-m64-vocab-memory-limit.json)

61 卡 5 的独立 GDN 台架使用实际 TP2 rank 的 48 层、24 个 value head 和显式八行滚动状态布局。GDN 递推完成时保留同样的 BF16 舍入，再在同一核执行 RMSNorm 和门控，继续保留 FP32 state 和各位置快照。8 路 × 8 行全部有效时，48 层整体从 11.717 降到 10.781 ms。其他有效布局从 6.877／9.917／8.072 降至 6.305／9.350／7.528 ms。四档有效输出、FP32 已提交状态和快照逐位一致。真实双卡整流候选与发布版分开。 [GDN 原始数据](validation/pypto-qwen38/tp2-round7-20261205/target-q8-gdn-gate.json) · [接入补丁](validation/pypto-qwen38/tp2-round7-20261205/q8-verifier-fusions-prototype.patch)

同卡原生 MTP3 `3e5d21c` 的整流为 312.53 tok/s，所有输出逐 token 匹配 AR。纯预填的量级相近，Orthrus／MTP3 分别为 5.539／5.638 秒。MTP3 进行了 65 次纯解码融合调用和 20 次混合融合调用，合计 10.049 秒，其中均含验证，纯解码融合还含下一步起草。另有 0.340 秒的独立 MTP 起草。Orthrus 第一个基线有 106 次验证，合计 6.952 秒，独立起草 4.726 秒，混合普通目标步再用 3.660 秒。同一流的差距主要发生在共同的纯预填之后。 [同卡原生形状与时长](validation/pypto-qwen38/tp2-round7-20261205/long-flow-mtp3-phase-profile.json)

### 支持更大验证组的 GDN 缓冲

当前部署在一次验证中最多保存八个请求的快照。将同一布局扩到 32 请求时，仅 FP32 GDN 快照每 rank 就要预留 18.00 GiB。新台架保存每个请求的首个完整快照，后六步各记录 FP32 decay、key 和 delta。拒绝后从首个快照重放已接受的步，沿用原始 FP32 更新顺序。布局按验证组行号存储，恢复时按真实槽号散回。按 48 层换算的 GDN 预留为 2.883 GiB/rank，两个容量值均不含卷积或 KV。

61 卡 2 实测四层、每请求八行，8／16／32 条活跃请求的有效 BF16 输出及恢复后的 FP32 状态逐位一致。物理槽按逆序分配，已提交长度覆盖 1 到 8。32 请求的参与计时阶段中位数分别为 4.046→4.380 ms（递推和写快照），以及 1.494→1.733 ms（恢复）。因此该候选主要解决一次验证覆盖更多请求时的显存问题。要判断大验证组是否整体更快，还需实测减少目标模型调用后节省的时间。 [实机数据](validation/pypto-qwen38/tp2-round7-20261205/target-wide-gdn-factor-storage.json) · [内核](validation/pypto-qwen38/tp2-round7-20261205/factor_kernel.py) · [台架](validation/pypto-qwen38/tp2-round7-20261205/target-wide-gdn-factor-bench.py)

另测了把 decay 和 key 合并写出、恢复时整组读取的布局。三档仍逐位一致。32 请求的递推加恢复由同轮完整快照的约 5.856 ms 增到 6.535 ms，48 层预算升至 3.094 GiB/rank。相较分开存放三个因子的布局，容量增加且相对完整快照的额外耗时扩大。保留分开的紧凑记录作为后续接入候选。 [合并搬运对照](validation/pypto-qwen38/tp2-round7-20261205/target-wide-gdn-factor-packet.json)

两项 verifier 融合的联合候选 `a69dbc7` 通过 32 项 CPU 检查和 13 个 PyPTO 程序编译。61 卡 4/5 完成模型加载和预热后，首个对照臂启动长输出流，在两个融合开关均关闭时遇到 AICPU 507018。该轮未完成有效整流计时，设备进程已退出。复验使用同一候选并增加失败前的调用形状捕获。部署继续使用 `8e343a0`。 [整流探针](validation/pypto-qwen38/tp2-round7-20261205/q8-verifier-fusions-serving-probe.py)

融合候选在 61 卡 0/1 的复验也在首个长流对照中报 507018，与 4/5 的故障同为 dispatch 154。捕获到的最后一次目标调用是 M1024、投影模式 9、融合选词模式 0。两边均未执行新的融合分支。现有证据把复现缩小到了候选代码生成后的普通大预填路径。另做一次仅将该形状切回常规投影的诊断。 [失败前设备调用](validation/pypto-qwen38/tp2-round7-20261205/q8-verifier-fusions-baseline-device-fault.json)

完整 27B 的紧凑验证候选从发布版独立接入。验证组容量可选 16 或 32，256 行决策容量只在 32 槽启用。卷积的完整快照和 GDN 的压缩快照使用不同步长，每个验证组提交后才能复用。CPU 检查覆盖了两种容量的分配尺寸和不兼容配置，33 项通过。按实际分配的银行粒度，32 槽的 GDN 加卷积快照申请为 3.5625 GiB/rank，低于发布版八槽的 4.6172 GiB/rank。这是由代码形状计算的预算，未含词表等工作区。待同流实测逐 token、跨页恢复与吞吐后再选择部署宽度。 [候选补丁](validation/pypto-qwen38/tp2-round7-20261205/compact-wide-verifier-prototype.patch)

vLLM 的 DFlash2 讨论已有同类容量分析，建议将 GDN 状态改为一个检查点和逐位置记录。其后续 CUDA 路径还讨论了把更新推迟到下一步。Orthrus 下一步起草也会读主模型已提交状态，延后写回需同时保证起草和验证都读到已接受的前缀。 [DFlash2 RFC](https://github.com/vllm-project/vllm/issues/61761) · [CUDA 延迟写回实现](https://github.com/vllm-project/vllm/pull/69160)

### 32 路紧凑验证的真实双卡对照

61 卡 0/1，真实 27B、BF16 TP2，固定 K8 head，32 个活跃槽再连续补入八条，每条生成 128 token。上下文 1024，单请求预填上限 32，单步预算 1024。候选 `53a17c3` 在同一进程交错切换验证组上限 8 与 32。四臂使用同一紧凑快照存储和起草路径。

| 验证组上限 | 实际平均接受数 | tok/s | 验证调用数 | 验证累计秒数 | TPOT P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4.857 | 234.56 | 106 | 6.909 | 83.98 |
| 32 | 4.854 | 251.29 | 43 | 5.688 | 72.74 |
| 8 | 4.854 | 235.36 | 106 | 6.907 | 83.46 |
| 32 | 4.854 | 251.20 | 43 | 5.677 | 72.85 |

后两臂实际接受数相同，总吞吐提升 6.73%，累计验证下降 17.81%。同卡、同流已测的原生 MTP3 是 312.53 tok/s。真实历史 head 跑 173.48 tok/s，平均接受 2.516。上述五流的输出均逐 token 匹配原生 AR。对 32 个物理槽逆序布置，在位置 255 以八行验证跨 KV 页，实际提交长度按 `1 + (i * 3) % 8` 覆盖 1 到 8，KV、卷积、FP32 GDN 及下一步全词表 logits 全部逐位匹配逐 token 参考。原始 JSON 的 `accepted_positions` 是旧的两槽展示字段，提交位置以探针输入为准。 [原始整流与逐槽结果](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-32-long-stream.json) · [回滚探针](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-state-probe.py)

在独立的融合诊断上，61 卡 6/7 将 M1024、投影模式 9 的预填统一切回常规投影后，四个 32 路长流均完成并匹配 AR。相同的诊断设置下，前后对照为 228.11／228.91 tok/s，只开 GDN 融合为 230.78，两项都开为 232.29，合计验证时间从 6.91–6.95 秒降到 6.62 秒。八个高编号槽的跨页状态和下一步 logits 也通过。该轮改了预填路由，不能将其成绩当作当前默认路径上的收益。融合仍保留在独立候选中。 [诊断原始数据](validation/pypto-qwen38/tp2-round7-20261205/q8-fused-long-stream-with-prefill-reroute.json) · [诊断改动](validation/pypto-qwen38/tp2-round7-20261205/q8-prefill-reroute-probe.py)

候选 `53a17c3` 的 16 槽和 32 槽分别在 61 卡 6/7、0/1 通过短流、长流和混合采样。9／16／24／32 并发的短输出回放、32 并发的真实 head，以及 128-token 长输出回放都与保存的原生 AR 输出逐 token 一致。每种容量均实际提交过满宽验证批。36 条混合请求及上下文尾部对照使用各自卡对的普通目标解码，随机数状态和生成 token 一致。默认八槽复验在四条短回放后报 507018，32 槽的下一轮交叉点扫描也在 M1024 预填报 507018。原部署和新候选仍分开。 [16 槽验收](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-16-service-qualification.json) · [32 槽验收](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-32-service-qualification.json)

### 32 路长输出的高接受数实测

同为 61 卡 0/1、32 运行加八条补位、每条生成 128 token。为避开已捕获的 M1024 预填问题，只将该形状切回常规投影，其他目标和起草计算相同。回放保留所有实际设备前向。所有生成输出逐 token 匹配 AR。

| 回放档 | 实际接受数 | tok/s | 验证调用 |
| --- | ---: | ---: | ---: |
| 近档首次 | 4.664 | 237.86 | 44 |
| 中档 | 5.585 | 257.11 | 38 |
| 高档 | 6.708 | 278.07 | 33 |
| 尽可能全收 | 6.792 | 283.09 | 32 |
| 近档复测 | 4.661 | 237.65 | 44 |
| 同卡原生 MTP3 | — | 312.53 | — |

最高实测仍比 MTP3 慢 9.42%。该组测不到实际交叉点，所以不做插值。默认八路在相同预填替换后通过了六条 greedy 流，但随后在混合检查阶段又遇到一次设备异常。候选 `8f5f300` 将已验证的 M1024 投影选择放回正常入口，随后用候选的正常服务入口单独完成端到端回归。候选已推 fork 的独立分支。 [原始数据](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-32-crossover-safe1024.json) · [候选代码](https://github.com/wangzili121/Qwen3.8-27B/tree/a2-orthrus-tp2-compact-verifier)

### 紧凑验证候选的服务回归

候选 `8f5f300` 在 61 的 0/1 卡以 32 路验证容量运行，在 6/7 卡以默认八路容量运行。两种配置都通过了 9、16、24、32 并发的短输出回放、32 并发真实 head 和 32 并发长输出回放，greedy 输出逐 token 匹配原生 AR。混合采样与上下文尾部的 token 和 RNG 状态也与同卡普通目标解码一致。32 路容量实际执行了 32 请求验证组，以及 31 请求的补位阶段验证组。 [32 路源码回归](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-32-release-shape.json) · [默认八路源码回归](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-default-release-shape.json)

0/1 卡上，32 路、每条 128 token、八条补位的完整流实测为 239.35 tok/s，平均接受 4.858。数值接近同卡发布版先前实测的 238.16–239.52 tok/s。原型的 251 tok/s 使用不同的大预填投影路由。正式入口采用常规投影的实测结果支持保留宽验证候选，并继续定位大预填性能与设备稳定性问题。部署分支维持 `8e343a0`。

### 32 路长流的耗时拆分

同卡、同一批 5120 个输出 token。按保存的设备调用阶段加总，原生 MTP3 的独立目标预填为 5.64 秒，融合目标调用为 10.05 秒（含混合预填、验证和部分起草），独立起草为 0.34 秒。紧凑验证原型中，普通目标步骤为 9.20 秒（含混合预填和单步解码），验证为 5.68 秒，独立起草为 4.74 秒，显式恢复为 0.38 秒。两组均与原生 AR 输出一致。融合调用内部的验证与起草时长没有单独的边界，阶段合计不能直接推导两种方案各自的纯验证耗时。 [MTP3 形状与阶段计时](validation/pypto-qwen38/tp2-round7-20261205/long-flow-mtp3-phase-profile.json) · [Orthrus 形状与阶段计时](validation/pypto-qwen38/tp2-round7-20261205/compact-verifier-32-long-stream.json)

稳定入口的整流为 21.39 秒，MTP3 为 16.38 秒，达到持平需要再省约 5.01 秒。两轮已记录的七次 M1024 调用从约 4.63 秒增加到 5.54 秒，恢复这部分只覆盖约 0.91 秒。后续验证同一次目标 forward 混排预填和验证，并按请求标记决定是否保存 GDN 回滚状态。将两类状态操作放进已有的卷积和 GDN 遍历，可以避免早期混排原型每层重复调度这两个阶段。起草成本仍需单独压缩。

### 黄区原生 AR 的续接 prefill 异常

61 卡 2/3 上，以原生 TP2 `3e5d21c` 重放黄区请求流，在第 30 批再次触发 `Packed greedy producer reported invalid logits`。请求为 AIME25 第 3 题，83 个输入 token，先处理 64 个 token，随后在 32 行的物理批中处理剩余 19 个。两个 rank 的最终隐藏状态及词表分数均为 NaN。另一次相同原生提交和卡对的重放通过前 180 批。这是原生 target 端的间歇复现，测试未运行 Orthrus 或 MTP 起草。 [请求重放记录](validation/pypto-qwen38/tp2-round7-20261205/company-native-gdn-nan-replay.json)

故障后读回的状态显示，最早出现非有限值的 GDN 递推 bank 是索引 3，对应第 5 个 Transformer block。rank 0 中有 16,384 个非有限元素，等于一个完整的 128×128 递推 head。该层两个 rank 的卷积缓存全为有限值，首个完整注意力层在当前块的 key cache 也为有限值。故障前一 token 的所有采样 key 均为有限值。这个读回是故障后截面，下一步检查同层进入短尾递推前的状态和 Q/K/V，才能区分上游传入和算子内首次产生。 [逐层读回](validation/pypto-qwen38/tp2-round7-20261205/company-native-gdn-nan-layer-audit.json)

两段递推对照使用同一个原生模型提交，把单请求、17–32 行且已有 Q/K 归一化的续接块交给现有 16 行递推两次。它在同版本镜像中通过了独立算子和完整 TP2 target 的设备代码生成。此处仅用于隔离 C128 路由，生产入口继续保留原实现。 [诊断补丁](validation/pypto-qwen38/tp2-round7-20261205/company-native-gdn-split-tail-diagnostic.patch)

将相同版本的原生 C128 GDN 取出，在 61 卡 0 上单层运行。物理批为 32 行，有效长度分别为 17、18、19、31、32，合成的非零递推状态每次重置，每档八次。逐次在零填充和 NaN 填充间交替，有效输出和递推状态在同长度下按位一致，全部有限。按逐 token FP32 递推作为参考，BF16 输出最大绝对误差为 7.63e-6，FP32 状态为 2.98e-8。该实验覆盖了单算子的尾行屏蔽，完整 TP2 图中的状态交接、共享工作区和运行时调度还需用整流复现验证。 [单卡原始数值](validation/pypto-qwen38/tp2-round7-20261205/company-native-c128-short-tail-61-npu0.json) · [独立算子探针](validation/pypto-qwen38/tp2-round7-20261205/company-native-c128-short-tail-check.py)

另一次 2/3 卡原生 AR 重放在第 93 批失败。AIME25 第 10 题总长 533，故障块从位置 512 起处理 21 个 token，物理批仍为 32 行。故障后 rank 1 的 GDN bank 6 最先出现 65,536 个非有限值，对应四个完整 head。同一层卷积历史有限。早先第 30 批的故障落在另一层和另一 rank。第 30 批的带前态读回复跑通过了该题，其前态数据不能代替第 93 批的故障前态。 [第 93 批重放](validation/pypto-qwen38/tp2-round7-20261205/company-native-gdn-nan-replay-batch93.json) · [第 93 批逐层读回](validation/pypto-qwen38/tp2-round7-20261205/company-native-gdn-nan-layer-audit-batch93.json)

### M1024 投影与 TP 通信隔离

候选 `73a73e4` 保留宽投影并新增使用常规 TP 归约的模式 11。61 卡 2/3 的 32 路基准在第一条控制流的 M1024 标准投影（模式 0）报设备错误 507018，候选模式还没有运行。这轮没有对照吞吐。此错误的失败形状和现象均与单请求续接块的 NaN 分开记录。 [失败前派发记录](validation/pypto-qwen38/tp2-round7-20261205/m1024-collective-standard-control-device-fault.json)

### GDN 短尾状态交接修复

原生 MTP3 在 61 卡 0/1 的第 151 批 MT-Bench 第 16 题也报告无效 logits。失败时处理续接的 21 个输入 token，两个 rank 进入 LM head 前的隐藏向量均为 NaN。短尾异常会影响共用此 prefill 代码的模式。 [MTP3 重放](validation/pypto-qwen38/tp2-round7-20261205/company-native-mtp3-prefill-nan-replay.json) · [实际设备输出](validation/pypto-qwen38/tp2-round7-20261205/company-native-mtp3-prefill-nan.json)

两段串行递推在 61 卡 6/7 跑完同一短流，但 32 条请求中有三条的 greedy token 序列哈希与原版不同。只清零 C128 残差的无效行也无法消除故障，AR 在 AIME25 第 3 题复现，Orthrus 在 MBPP 第 116 题复现。这两种改动保留为定位对照。

61 卡 4 的单算子对照直接复现了异常。两臂使用同样的模型源代码基线、CANN 和合成 GDN 前态。原版首次执行 17-token 块时，有效输出有 4,352 个非有限值，GDN 状态有 32,768 个非有限值，等于两个完整 head。替换短尾的跨核交接为明确的设备任务依赖后，五档长度的 40 次全部有限，原版同卡其余 32 次正常调用与候选逐位一致。此前卡 0 正常完成的 40 次也与候选逐位一致。

候选保留 C128 的 FP32 矩阵乘与 BF16 舍入，只在单请求的不足 128 token 的算子调用中分开执行预测、残差、贡献和状态提交。128-token 完整块和更长的 fused scan 继续走原路径。原生分支候选为 `9b87ffb`，Orthrus 分支候选为 `1538410`。本记录提交时，真实 TP2 故障流仍在验收。 [同卡原版](validation/pypto-qwen38/tp2-round7-20261205/c128-ordered-tail-npu4-baseline.json) · [同卡候选](validation/pypto-qwen38/tp2-round7-20261205/c128-ordered-tail-npu4-candidate.json) · [改动](validation/pypto-qwen38/tp2-round7-20261205/c128-ordered-tail-patch.py)

### 以相同短预填修复重建 TP2 基线

黄区评测入口 `a7c323f0` 使用共同的 GDN 短块修复。性能矩阵使用带同一修复的原生主仓 `adeaeb1` 和紧凑 verifier 候选 `e6ce476`。在 61 的 0/1 卡，32 个槽、1024 全局预算、单请求 prefill 32，纯 AR 已完成 1、2、3、4、8 和 32 活跃请求。32 路还连续补入八条请求。原始未修复版的输出和吞吐独立保留。 [纯 AR 摘要](validation/pypto-qwen38/tp2-gdn-refill-20261207/repaired-native-ar-summary.json)

短 prefill 候选把独立请求的归一化与递推合批，沿用单请求内逐 token 的计算顺序。61 卡 4 上用真实 TP2 单 rank 形状、打乱的物理槽、非零初始状态和 NaN 填充对照，1、2、4、8、16、32 路的有效 BF16 输出和 FP32 状态均逐位一致。8 路单层中位耗时由 3.036 降到 2.762 ms，32 路由 6.333 变为 6.446 ms，其余档没有一致收益。部署保留当前短块递推。 [测点](validation/pypto-qwen38/tp2-gdn-refill-20261207/grouped-short-prefill.json) · [独立探针](validation/pypto-qwen38/tp2-gdn-refill-20261207/grouped-short-prefill-check.py) · [候选差异](validation/pypto-qwen38/tp2-gdn-refill-20261207/grouped-short-prefill.patch)

修复版原生 MTP3 在同卡、同输入、同配置下完成 1、2、3、4、8、32 路，与 AR 逐 token 一致。各档为 48.54、76.57、92.57、112.61、143.81、340.78 tok/s。 [同卡基线与阶段时间](validation/pypto-qwen38/tp2-gdn-refill-20261207/ar-mtp3-summary.json)

在 61 卡 6/7，用同一个 32 槽服务进程比较按实际小批次选择 M16/M32 融合 greedy 输出。1、2、4、8 并发的 greedy 输出均等于普通目标解码，混合温度 1 的输出和随机数状态逐位一致。单、双并发的端到端中位变化都小于 0.2%。四并发设备验证累计由 1.122–1.124 秒降到 1.104–1.105 秒，但该臂接受数也略低，端到端中位吞吐由 108.68 变为 106.37 tok/s。八并发只命中一次小批次融合，仍保留现有路径。 [同进程 A/B](validation/pypto-qwen38/tp2-gdn-refill-20261207/live-greedy-epilogue-ab.json) · [探针](validation/pypto-qwen38/tp2-gdn-refill-20261207/live-greedy-epilogue-ab.py) · [候选差异](validation/pypto-qwen38/tp2-gdn-refill-20261207/live-greedy-epilogue.patch)

修复后的同卡矩阵完整结束。配置为 61 卡 0/1、TP2、每步预算 1024、单请求 prefill 上限 32。1–8 路使用 64 个输出 token 的滚动请求流，32 路使用 40 条请求，每条输出 128 token。所有原生 MTP3 和 24 组 Orthrus greedy 输出与修复版 AR 逐 token 一致。受控回放包含实际起草和验证耗时。 [三路完整数据、阶段时间和运行入口](validation/pypto-qwen38/tp2-gdn-refill-20261207/matched-matrix)

| 并发 | 原生 MTP3 tok/s | 约 4.8 接受的 Orthrus tok/s（实际接受） | 测得过线的最低接受数 | 区间内插值 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 48.54 | 44.32（4.727） | 6.000 | 5.61 |
| 2 | 76.57 | 73.71（4.682） | 6.086 | 5.30 |
| 3 | 92.57 | 84.59（4.828） | 6.038 | 5.88 |
| 4 | 112.60 | 108.67（4.744） | 6.057 | 5.10 |
| 8 | 143.81 | 137.15（4.899） | 6.364 | 5.48 |
| 32 | 340.78 | 257.70（4.938） | 未过线，最高测到 6.341 | — |

真实 head 在 1、2、3、4、8、32 路分别平均接受 2.247、2.253、2.178、2.280、2.254、2.507 个。对应吞吐为 29.88、48.29、51.93、68.81、97.53、175.96 tok/s。插值来自同配置的相邻观测点，32 路最高档为 291.03 tok/s。单并发约 4.8 档落后约 0.50 秒，起草累计 1.72 秒、目标验证设备累计 1.81 秒。两边的预填设备累计约 2 秒。后续优先减少同轮起草与验证开销。

64 行融合 greedy 在 61 卡 4/5 的八并发整流中每次命中 19 次，greedy、混合采样和 RNG 均与对照一致。两次对照的验证设备耗时在 1.339–1.350 秒，融合为 1.304–1.312 秒。端到端吞吐中位数为 137.05 和 137.59 tok/s，融合组实际接受数也略高。保留实机测点，部署维持原 verifier 路由。 [A/B 结果](validation/pypto-qwen38/tp2-gdn-refill-20261207/target-m64-greedy-ab.json) · [候选差异](validation/pypto-qwen38/tp2-gdn-refill-20261207/target-m64-greedy.patch)

目标 logits 的容量固定。Orthrus 现在在 packed row shape 变化时只重分配 hidden，沿用同一个 logits 缓冲，并继续按前向 epoch 校验读取。在 61 卡 6/7，八并发的计时段由每轮 25–27 次 logits 分配降为 0，32 并发从 16 次降为 0。端到端中位吞吐分别为 135.71→136.44 和 260.41→260.07 tok/s。两档全部 greedy 输出一致，混合温度 1 的输出及 RNG 状态逐位一致，34 项 CPU 测试通过。代码已同步到 fork 的紧凑 verifier 分支。 [缓冲复用 A/B](validation/pypto-qwen38/tp2-gdn-refill-20261207/target-logits-reuse-ab.json) · [运行入口](validation/pypto-qwen38/tp2-gdn-refill-20261207/target-logits-reuse-ab.py) · [部署源码](https://github.com/wangzili121/Qwen3.8-27B/commit/57b4165ece33902fdbd12d56dbcaadf077e0e695)

对 fork 发布候选 `57b4165` 在 61 卡 6/7 补测连续补位。5、7、9、16、17、20、24、31 路每档都达到了指定活跃请求数，复用 5 个槽，真实固定 head 产生的 greedy 输出与整个请求普通解码逐 token 一致。槽 31 至 24 的额外拒绝回滚跨过 KV 分页，覆盖消费长度 1–8。每槽的 accepted KV、卷积、FP32 GDN 状态和下一步完整词表 logits 逐位一致。 [容量和跨页原始记录](validation/pypto-qwen38/tp2-gdn-refill-20261207/capacity-qualification)

在同卡矩阵的 32 路近 4.8 档，Orthrus 比 MTP3 多 4.84 秒，累计起草为 4.71 秒、验证设备累计 5.61 秒。保持同一调度时，即使完全省去起草仍有时间差。八路的普通目标混合步耗时 2.47 秒，整段差距约 0.35 秒。两档后续都应继续单独测量目标调度与验证成本。 [完整阶段计时](validation/pypto-qwen38/tp2-gdn-refill-20261207/matched-matrix/summary.json)

完整 greedy 块的设备内 compact 回滚在 61 卡 6/7 完成 A/B。1、3、8 并发的候选与普通目标 greedy 输出一致，混合温度 1 的输出和随机数状态也一致。单并发的独立回滚耗时约从 75.5 ms 降至 6.5 ms，端到端中位吞吐从 45.61 到 45.97 tok/s。三并发为 87.03→87.67，八并发为 138.45→138.54 tok/s。该原型已确认省去了大部分独立回滚调用，端到端收益约 0.1%–0.8%。 [原始 A/B](validation/pypto-qwen38/tp2-gdn-refill-20261207/inline-compact-restore-ab.json) · [候选差异](validation/pypto-qwen38/tp2-gdn-refill-20261207/inline-compact-restore.patch)

### TP2 普通 target 打包与 M256 设备实验

`f8926e8` 复用已有批量打包处理 Orthrus 的普通目标请求。双卡 1、8、32 并发与 AR 逐 token 一致，混合采样输出及 RNG 状态相同。32 并发受控回放的平均接受数同为 4.940，普通 target 外层开销从 106.8 降到 53.9 ms，吞吐为 261.08 → 261.74 tok/s。M256 SwiGLU 的融合和合并读取均通过逐元素对照，设备时间仍以原实现最快。独立 M256 分组 TP 归约通过精度检查，128 次归约从 53.96 降到 49.49 ms。真实 27B 的 32 路单次起草为 160.01 → 157.89 ms，全词表逐元素一致。真实 head 和受控回放的端到端吞吐基本持平，保留为实验候选。[设置、源码和原始数据](validation/pypto-qwen38/tp2-target-packing-20261207/)

### 成对 target 投影

在同两张 A2、真实 27B worker 的 32 并发连续补请求回放中，平均接受数约 4.939，成对 FFN 与 Q/Z 投影使吞吐从 258.85 提到 282.12 tok/s。七次 M1024 普通 target 合计 4.775 → 3.960 秒，二十一次 M256 验证合计 4.232 → 3.582 秒。相同真实冻结 head 为 178.97 → 188.56 tok/s。六组 greedy 逐 token 匹配 AR，混合采样输出与 RNG 一致。另验了 GDN 延迟提交，状态精确，按 48 层与 32 槽估算每 rank 可减少 2.039 GiB recurrent snapshot。全接受时额外回放使总时间增加，保留为显存实验。[形状、数据与复现](validation/pypto-qwen38/tp2-target-projections-20261207/)

正式部署分支更新为 `1ccbd42`。32 槽跨页验证的已提交 KV、卷积、FP32 GDN 状态和下一步 logits 全部逐位一致。同两张 A2 的原生 AR/MTP3 为 204.08/343.10 tok/s。部署版回放在平均接受 4.938、6.347、6.808 时分别为 275.89、321.59、334.70 tok/s，四组含真实 head 的输出均与原生 AR 逐 token 一致。最高测点仍低于 MTP3 约 2.4%，未形成可插值的超越区间。[原始运行和对齐检查](validation/pypto-qwen38/tp2-target-projections-20261207/serving/)
