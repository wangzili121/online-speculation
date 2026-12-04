# Orthrus-DSV4.1 PyPTO 优化台账

范围包括 Draft、Verify、前缀提交、在线反向与更新，以及相应的 Serving 调度。A3 1127 对接版和早期 resident／1122 路径分别记录。跨版本的耗时需要按同一条件配对复测。

每次新增一行，填写版本或源码指纹、设备与工具链、形状和有效工作量、历史长度与页配置、精度参考与门槛、预热与采样数、基线和候选时间、是否采用及原始报告。默认时间为中位数，设备窗口、同步调用、传输、冷启动分别标明。旧资料缺项记为「未记录」。局部计时不能相加推算整模吞吐。K 含 anchor。

固定输入矩阵、每轮算子对照和代表层的性能记录见 [性能日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md)。

## 当前 A3 路径的优化覆盖

基模已有 40 层驻留 Prefill 和 Decode 图，提供 W8A8 权重布局、分页缓存、TP/EP 通信及各层 Attention。Orthrus 复用能满足相同契约的入口。Draft 的双向块、候选验证和在线梯度为新增工作量，分别查验实际调用链与计时证据。

| 路径 | 当前实现及已有优化 | 现有证据和仍需测的形状 |
| --- | --- | --- |
| Draft QKV、RoPE 和 Wo | BF16 Q-A/KV 合并投影，复用 NZ、GEMM、RoPE 和原生 TP 输出归约，末 N 层可留存梯度所需边界 | 早期真实权重验证覆盖 K8/K16/K32。当前图仍需分别量出 K8/K16 的投影、通信和采集开销 |
| Draft SWA、C1A/C2A 与 Indexer | 滑窗解包与双向 Attention 合并，短前缀枚举，长前缀 Top-K，Reuse 层共用已解包历史 | 早期的融合和跨层复用有配对数据。当前有 K8 分页正确性，尚缺短/长上下文的整段配对性能 |
| Draft MoE、mHC 和 Engram | 复用基模的 MoE 子层及通信协议，按有效位置调度。共享输入镜像预注册，Engram 仅准备必要的 Draft 行 | 已测上传与输入精度。多 DP 下 MoE 路由、通信和整图派发的耗时仍要分项 |
| Verify、Accept 和采样 | 复用基模 Decode 整图，设备 greedy 和有限值检查，直接提交已接受前缀，按需回读教师 | 当前有 C2A、采样和回读的配对数据，接受/拒绝与目标一致性还需同题在整模验证 |
| Online TV/KL、LM head、末端 Norm/mHC | 手写 VJP，保留 FP32 loss 和 BF16 logits 梯度。TP 下发 loss 梯度分片并归并输入梯度，末端梯度留在设备 | 当前 TV/KL 有配对实测。LM head 和 mHC 的既有对照主要来自早期版本 |
| Online Attention、Q/KV 和 Wo | 用同一前向的 LSE 与状态重放双向 Attention。教师反馈跨多轮收集时沿捕获前缀重放历史，Wo 和 QKV 输出参数梯度 | 早期真实权重用例有精度和耗时。当前重点测有效教师行、历史有效段、部分尾块、last-1/2/4 |
| Online MoE、EP 交换、共享专家和 router | 原生 W8A8 驻留权重上计算输入梯度，包含 EP 发回与 TP 归并 | 有早期真实专家、路由和低活跃 rank 数据。当前需分开量化反量化、专家反向、EP 交换与返回，覆盖集中路由和稀疏路由 |
| Adam、发布和 Serving | 设备梯度统计、FP32 Adam、D2D 发布。已优化输入/教师回读、多 DP 调度和版本隔离 | 云道 GSM8K K16、last-1 已取得约 1.09× 的在线吞吐。合并回读回接 0.0.2 后的 16 卡收益仍待测量 |

## 2026-12-05 Adam 单次提交与 Draft 输入直写

Adam 将每个参数的 FP32 apply、转换执行权重和 D2D 发布放在一次提交里。所有梯度检查完成后才开始提交，发布完成后才推进 head 版本。初始化单独使用只读执行权重的图。研究报告把融合阶段计入 `apply_publish_seconds`。

| 项目 | 配置 | 基线 → 候选中位数 | 精度 |
| --- | --- | ---: | --- |
| Adam apply＋发布，Q-A/KV | 111 910B3 单 rank，BF16 9,175,040 元素，6 预热＋40 对阻塞计时 | 35.696 → 18.038 ms | FP32 状态和执行权重逐位一致 |
| Adam apply＋发布，Q gamma | 同上，BF16 1,280 元素 | 35.186 → 17.860 ms | 逐位一致 |
| Adam apply＋发布，sink | 同上，FP32 16 元素 | 35.123 → 17.610 ms | 逐位一致 |
| Draft 宿主准备，当前 Lib | 111，真实 W8A8，K16，容量 512／16384，24 预热＋1200 对 | 1.750 → 1.656／1.825 → 1.722 ms | 输入镜像逐字节一致 |
| Draft 宿主准备，云道 0.0.2 | 111，同上 | 1.979 → 1.674／2.053 → 1.742 ms | 输入镜像逐字节一致 |

两层 Adam 的有效、非有限和恢复更新通过单卡对照，执行权重对 Torch 最大绝对误差为 0。TP4／EP16 的 18 张 Adam 图通过编译。同版本 A3 CPU 模拟通过双 DP 的权重发布，并覆盖监督来自 DP1 的情况。副本逐位一致，执行权重对 Torch 最大绝对误差为 3.73e-9。外部实验机的双卡在 HCCL 初始化阶段失败。单卡耗时排除跨 rank 传输，云道整模吞吐另测。Draft 只计宿主组装，真实权重对照同时覆盖 K4/K8/K16/K32、512/16384 和分页边界。[本轮性能与精度报告](validation/dsv41/pypto-a3-fused-adam-draft-staging-20261205.json)

## 2026-12-05 窄 Verify、教师回读和 Adam 写回

Serving 支持 K16 Draft、Verify 宽度 4 和 7 行教师反馈。宿主用相同的 greedy token 序列对照宽度 4/8、3/7 教师行、直接回读和普通回读，覆盖连续拒绝以及上下文尾部的单 token 回退。Serving 套件相关测试 33 项通过，固定云道镜像的组合补丁通过 16 项反馈测试和共享缓冲复用测试。整模比较记录每个输出 token 的 Draft 和 Verify 耗时。

| 路径 | 配置 | 基线 → 候选阻塞中位数 | 精度与处理 |
| --- | --- | ---: | --- |
| 0.0.2 预注册教师回读 | 111 单卡既有测量，FP32 16×129280，7 行按 1+3+3 次提交，5 预热 / 36 计时 | 18.754 → 7.293 ms | 教师逐字节一致。计时包含搬运、保留、有限检查和上传，排除模型图。云道开关已接通 |
| Adam 算子内写执行权重 | 111 单卡，Q-A/KV BF16 9,175,040 元素，6 预热 / 40 对 | 56.675 → 56.033 ms | FP32 状态和权重逐字节一致。候选归档 |
| Adam 算子内写执行权重 | 同上，Q gamma BF16 1,280 元素 | 35.410 → 35.351 ms | 逐字节一致。候选归档 |
| Adam 算子内写执行权重 | 同上，sink FP32 16 元素 | 34.765 → 34.731 ms | 逐字节一致。候选归档 |

Adam 候选把执行权重转换放进 Adam apply，发布读取执行权重。两层有限、非有限和恢复的版本顺序为 `1,2,2,3`，与基线范数和裁剪系数一致。单卡覆盖本地权重，跨 rank 发布的收益待测。[Adam 本轮逐对计时](validation/dsv41/pypto-a3-adam-writeback-20261205.json) · [教师回读原始数据](validation/dsv41/pypto-a3-direct-teacher-20261201.json)

## 2026-12-04 云道 Adam 回接

云道 0.0.2 实验增加 `GSM8K_LAST_LAYERS` 与 `GSM8K_ADAM_READBACK`，便于保持数据、head、生成配置和更新频率一致，分别对比层数和回读。更新汇总记录反向、梯度暂存与统计、Adam 及发布的每步中位耗时。

| 验证范围 | 设备与配置 | 逐参数 → 合并回读中位数 | 精度 |
| --- | --- | ---: | --- |
| 梯度统计 D2H | 111 单卡，last-1，7 组参数，6 预热 / 30 交替计时 | 11.507 → 0.899 ms，14 → 1 次 | 逐字节一致 |
| 梯度统计 D2H | 111 单卡，last-2，14 组参数，同上 | 22.705 → 0.888 ms，28 → 1 次 | 逐字节一致 |
| 梯度统计 D2H | 111 单卡，last-4，28 组参数，同上 | 45.270 → 0.889 ms，56 → 1 次 | 逐字节一致 |
| 两层 Adam 更新与发布 | 111 单卡，7 个教师位置，18 张优化器图 | 处理连续有效、NaN、恢复更新 | 版本 `1,2,2,3`，应用状态、范数和裁剪系数与旧路径一致，执行权重对 Torch 最大绝对误差为 0 |

单卡为固定云道镜像的回接对照，既有 TP4/last-2 实卡结果为 66.553 → 3.803 ms，76 → 4 次回读。回读计时排除算子和整步更新耗时。K16、容量 512、单请求、TV 的 last-2 EP16 Draft 和在线图共 32 张、55 个 callable，已用同镜像编译并完成宿主注册。[本轮原始样本](validation/dsv41/pypto-a3-cloud-last2-adam-20261204.json) · [既有 TP4 记录](validation/dsv41/pypto-a3-adam-readback-20261201.json)

## 2026-12-03 TV 反向与 Draft 捕获

使用云道 0.0.2 的 PyPTO 2e31e0c、Simpler a5349f4、PTOAS 0.78。在 111 的 910B3 上对全词表 FP32 16×129280、tile 1280、BF16 梯度做 5 次预热与 30 次交替配对。历史长度和分页与这个 loss 算子无关。测试包含精确相同分布、词表边界及 12/20/30/40 的学生 logits 间隔。

| 路径 | 有效行 / 配置 | 设备窗口中位数 μs | 阻塞调用中位数 ms | 精度与状态 |
| --- | --- | ---: | ---: | --- |
| TV | 1 行 | 700.35 → 412.77 | 38.33 → 39.77 | 相同分布梯度全零 |
| TV | 7 行 | 705.04 → 416.27 | 17.50 → 17.22 | 峰值梯度最大相对误差 0.250%，整体最大绝对误差 1.24e-5 |
| TV | 15 行 | 705.27 → 417.51 | 17.43 → 17.14 | 峰值梯度最大相对误差 0.287%，无效行全零 |
| Forward KL 对照 | 7 行 | 419.65 → 419.98 | 21.44 → 21.30 | loss 与梯度逐位一致 |
| Serving Draft 教师捕获绑定 | K16 last-1、DP4/TP4/EP16、16 个图参数 | — | 0.15018 → 0.00128 | 2,000 次轮换 owner，设备地址、rank 与形状不变 |
| Adam | 7 行，真实第 39 层 Q gamma、单卡 | — | — | 零／有效／非有限／恢复四步版本为 0／1／1／2，跳过的步骤权重逐位一致 |

TV 用正负概率质量和持平质量直接求中心化梯度。旧版把两个接近的数相减，峰值 token 的微小梯度会丢失或变号。7 行的设备窗口降低 41.0%，阻塞调用降低约 1.6%。Serving 计时只含 Python 绑定，使用真实 EP16 图元数据和测试地址句柄。捕获在所有采样行通过有限检查后才交给 learner。

同一工具链以真实 W8A8 第 39 层 mHC、路由、共享专家及专家权重做 EP16 单层 CPU 重放，K16，教师按 2+1+4 行收集，覆盖 38 个专家路由 ID。TV 为 0.9910334，loss、LM head、末端 mHC、FFN 后处理的梯度有限且非零，返回的 FFN 输入梯度相对 L2 为 0.1278%。每个 EP rank 的专家槽复用该 rank 的一组真实权重。重放的教师 logits 为构造用例。

[TV/KL 原始计时](validation/dsv41/pypto-a3-tv-saturated-20261203.json) · [捕获绑定逐轮样本](validation/dsv41/pypto-a3-draft-capture-binding-20261203.json) · [单层重放和 Adam](validation/dsv41/pypto-a3-online-layer-replay-20261203.json)

## A3 1127 驻留路径

| 算子或阶段 | 版本与改动 | 配置与样本 | 配对耗时 | 精度或状态检查 | 原始报告 |
| --- | --- | --- | --- | --- | --- |
| Draft、Verify、验收调度原型 | 全词表回读 → 紧凑结果 → 一次设备调度 | 单卡 L2，K8，FP32 词表 129280，接受 0/3/7，9 热身 +120 轮 | 同步墙钟 64.674 → 35.124 → 17.790 ms，回传 7,757,280 → 288 → 64 B | 输出 token 和接受长度精确一致，6 个 NaN/Inf 用例拒绝 | [L2](validation/dsv41/pypto-a3-schedule-l2.json) |
| Draft、Verify、验收调度原型 | 同上，Lib c2396a5，实验仓 f98f8e5 | 四卡 L3，同 logits、K8 和样本数 | 墙钟 85.479 → 39.344 → 19.904 ms，P95 135.150 → 88.005 → 44.100 ms | 四 rank 均通过 0/3/7 接受分支，6 个非有限值用例通过 | [L3](validation/dsv41/pypto-a3-schedule-l3.json) |
| C2A 提交原型 | 备份、还原、重放 → 暂存压缩尾槽＋独立设备提交 | 单卡、真实 W8A8 第 2 层，K8/K16，anchor 31/32/127/253/255。计时 K8、anchor 31、提交 1 行，3+30 | 含宿主提交 37.245 → 34.789 ms | 5 组 ring、FP4、scale 和续跑解码逐位一致 | [提交原型](validation/dsv41/pypto-a3-c2a-commit.json) |
| C2A 直接保留前缀 | Lib 23d8520，32 行环保存前驱，省掉拒绝后的基模重放 | 单卡第 2 层，K8/K16，同上 5 个 anchor 共 29 组。计时 K8、anchor 31、提交 1 行，3+30 | 含宿主提交 35.312 → 16.663 ms。独立基线 | FP4、scale、ring 前驱和后续输出逐位一致 | [直接保留](validation/dsv41/pypto-a3-prefix-c2a.json) |
| Draft SWA/C1A/C2A 历史可见性 | 缩小冻结块到 K8 | 单卡，anchor 257/513/1027，改写未提交尾部 | 未记录 | SWA 和两类 Indexer 不受尾部改写影响。SWA 对 Torch 输出最大绝对误差 2.08e-6，LSE 4.77e-7 | [K8](validation/dsv41/pypto-a3-k8-cache-visibility.json) |
| Draft 输入布局 | Lib 6d7dd1e，上传两行 embedding 与必要的 Engram 行，设备展开 | 单卡、真实 checkpoint，K8/K16/K32，312 组哈希。仅计每 rank 两个字段的上传 | K8 0.358→0.271、K16 0.374→0.265、K32 0.460→0.272 ms | 哈希、展开和主机准备逐位一致。K16 1,703,936→143,360 B | [紧凑输入](validation/dsv41/pypto-a3-compact-draft-seed.json) |
| Greedy 有限性标志 | 在设备写 ID 与整行有限性标志 | 单卡 FP32 16×129280，5+30 | 阻塞调用 17.179→17.180 ms | 并列取最早与 NaN/+Inf/−Inf 检查通过 | [紧凑采样](validation/dsv41/pypto-a3-prefix-sampler.json) |
| Greedy 向量归约 | Lib 753bc0c，替代逐 tile 排序，屏蔽无效行，词表 tile 1280 | 单卡 FP32 16×129280，有效行 0/1/8/16，5+100 | 设备窗口按有效行 308.10→41.98、307.77→78.75、307.75→80.55、307.84→81.32 μs。阻塞调用 16.52–16.74 ms | ID 与 Torch 一致。跨 tile/同 lane 并列、FP32 极值、正负零、非有限值通过 | [向量采样](validation/dsv41/pypto-a3-active-greedy.json) |
| Prefill／回退 Decode 回读 | Lib 5633e3f、Serving d90c23d，只取采样记录 | 单卡、1 行 FP32 词表 129280，Torch 单线程，5+100，输入驻留 | D2H＋主机检查 3.034→0.320 ms，517,120→32 B | greedy ID 一致，教师保留全词表 | [回读](validation/dsv41/pypto-a3-greedy-readback.json) |
| 冻结 Draft/Verify 跨 DP 合批 | Lib 5633e3f、Serving 9137e4e，动态补位与全 AR 回退 | host 四 DP，K8，每 DP 1 请求 | 整模未测。脚本支持同题同并发 AR 对照 | 宿主逐 token、取消和 slot 复用通过 | [实验入口](ORTHRUS_DSV41_PYPTO_A3.md#冻结-head-的多-dp-对照) |
| 在线前缀教师 | 通过已提交前缀分段补齐教师 | 单卡，7×129280，1+3+3 有效行，拒绝行填 NaN | 未记录。有效教师上传 3,619,840 B | 与一次性输入的 loss/梯度逐位一致。对 Torch loss 最大绝对差 4.77e-7、梯度 2.85e-8 | [前缀采集](validation/dsv41/pypto-a3-prefix-online-teacher.json) |

## 2026-12-01 Draft 固定输入与 CPU Engram 查表

重用固定 mask embedding、会话内不变的 mHC 输入，以及 K8/K16/K32 最后一行仅由 mask 决定的 Engram。C1A 和 C2A 共用提交页表检查。111 的真实 W8A8 模型表在 K4/K8/K16/K32、容量 512/16384 下，完整 CPU staging 组装中位数降低 2.1%–6.4%，输入镜像逐字节一致。单独计量 2–8 行 CPU Engram 查表，111 真实权重下降 5.1%–9.8%，61 合成表下降 5.7%–11.4%，覆盖重复 ID 和补零。实卡 seed 精度与 EP16 图编译通过。[本轮性能表](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-draft-固定输入与-cpu-engram-查表)

## 2026-12-01 Adam 梯度诊断合并回读

固定运行时使用现有 `copy_stacked_from` 一次性回读每个 TP rank 的梯度诊断槽位。保持相同的 FP32 加法顺序和非有限梯度拒绝规则。TP4 last-1 从 38 次回读降到 4 次。111 实卡补测 last-1/2/4 回读中位数分别下降 88.5%、94.3%、97.2%，回读逐字节一致。随仓的 `validate_dsv41_pypto_packed_adam.py --a3-baseline` 可以载入配套的旧版 `adam.py`，比较两条路径的范数、裁剪系数和权重版本，并校对 Adam 与 Torch 的输出。[本轮记录](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-adam-梯度诊断合并回读)

## 2026-12-01 Verify 行索引与在线采集上传

按已校验的页表直接生成 Decode/Verify 缓存行，embedding 只生成 FP32 padding 版本。Prefill 保留原来的通用路径。在线 Draft capture 将 owner 上传替换为 capture bank，避免串行第二次上传和主机镜像复制。配对覆盖 Verify 1/2/4 个 DP 和容量 512/8192/16384，在线采集覆盖 K16/K32 与容量 512/16384。

复测用 `benchmark_dsv41_a3_packed_inputs.py --baseline` 传 Lib `761df85` 的 `packed.py`，设置 `--warmup 24 --rounds 240`。上传用 `benchmark_dsv41_a3_staging_pool.py --capture-upload` 与同一设备可见性。反向实测用 `validate_dsv41_pypto_packed_ffn_mhc.py --a3-lib-baseline` 指定基线 `online/`，记录有效监督行和真实 mHC 权重层号。[本轮性能表](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-verify-行索引与在线采集上传)

## 2026-12-01 SWA 布局融合与 Draft 主机打包

压缩 Attention 归并复用片上 tile 直接读 head-major SWA 输出。K4 的候选变慢，继续使用独立布局任务。Draft 的 TP peer 和 owner 共用一次字段准备，owner 仅补独有的 logits 行号。对 Verify 尝试整张复制和逐字段广播，保留原有路径。新的端到端报告记录同题 greedy 对照、真实 wall tok/s 和 10% 门槛，另报告扣除同步更新时间的估算。[本轮性能表](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-draft-swa-布局融合与-serving-输入打包)

复测时从 Lib `222e807` 导出 `sparse_attention.py` 和 `resident.py`。用 `benchmark_dsv41_a3_compressed_history.py --sparse-baseline` 指向前者，加 `--head-major-swa`，指定 K 和报告路径。连续短前缀加 `--shared-prefix`，离散选择仍用逐 query bank。使用 `--trace-log` 时把进程标准输出和错误输出写入同一个日志。主机用 `benchmark_dsv41_a3_draft_preparation.py --baseline` 指向先前的 `resident.py`，并设 `--rounds 1200`。

## 2026-12-01 教师反馈和 QKV

Lib `45b130a`、`222e807` 与 Serving `45540d6`。在线教师直写独立注册缓冲，分次保留提交的行并从原缓冲上传，避免 clone 和 cat。QKV 反向采用四头分组并成组清零。正向尺寸调优以及八头反向候选实测后保持原选择。每个算子阶段使用相同输入和精度口径配对，保留失败与回退的形状。主模型与 Orthrus 的整模比较仍按相同请求、上下文和并发记录。[性能日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-在线教师反馈直接回读与-qkv-调优)

## 2026-12-01 Wo、FFN Post 与 Verify 输入准备

Lib `0eb2d7a` 把 SWA 输出的转换与散写按 head 分组。K4/K8 使用四头，K16/K32 使用八头。FFN Post 的 K16 数据梯度和系数梯度共享一次调度，各任务仍可并行；K32 继续分开提交。Verify 复用页表槽位并消除多余的 Decode staging 复制。已保留不同 head 分组、三种 FFN 反向候选及按并发和容量展开的主机样本。

在相同工具链、模型及单卡设备上，用 `benchmark_dsv41_a3_wo_ffn_post.py` 的 `wo` 或 `ffn` 子命令复测。`--baseline` 分别指向旧版 `projections.py` 或 `ffn_tape.py`，`--block` 指定 K，`--trace-log` 与标准输出重定向到同一文件。`wo` 同时传 W8A8 `--checkpoint`。主机用 `benchmark_dsv41_a3_packed_inputs.py --baseline /path/to/old/packed.py --output /path/to/report.json` 复测。配置、配对结果与分项证据见 [当轮日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-swa-输出投影ffn-post-反向与-verify-输入准备)。

## 2026-12-01 压缩前缀调度和归一化反向融合

Lib `45f4c3b` 与 Serving `008c35b`。K4 有序共享前缀采用分段优先调度，缩短设备短前缀路径。宽块动态调度与双路径候选在满 512 行存在回退，继续使用已有实现。融合最终 RMSNorm 和 mHC 反向，同时复用到 last-4 两层之间的输入反向。Verify 回读的主机解包保留有限性检查，在线反馈回退调用设备 greedy。配对耗时、拒绝的候选、完整样本与精度结果见 [当轮日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md#2026-12-01-压缩历史调度归一化反向与-verify-回读)。

## 2026-12-01 K4 / K8 的设备和 Serving 边界

- K4 Draft 保留四个有效位置。SWA 用 32 字节对齐的 softmax 工作区，压回四行 LSE。Indexer 写四行长度，Attention 的 TP 归并按四行分块。
- K4/K8 设备对照分开记录压缩 Attention、SWA 与 Indexer 精度、以及 Verify/Accept 的真实 W8A8 C2A 层状态。整图编译和宿主注册用于交付检查。
- Serving 支持四行 Verify。K16 的在线路径可用三行教师反馈。K8 last-1 探针将末端 Norm、Wo、Attention、QKV 的小块适配留为待优化项，按现有 FP64 对照和设备实测验收。

[小块原始数据](validation/dsv41/pypto-a3-k4-k8-20261201.json) · [性能日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md)

## 2026-12-01 短前缀共享与固定 Serving 矩阵

工作流对照 infra-playground 996a3a0 和 serving-blueprint 5d28dc7。短前缀重复的 FP4 解包和 BF16 写回随 K 增长。单个 DP 内一个 Draft 请求共享同一页表和历史长度，短 C1A/C2A 选择相同，因此各 query 共享已解包 bank。Attention 数学、在线反向保存的索引和长前缀路径维持原契约。Verify 用扩展视图直接填驻留上传镜像，省掉一次 FP32 mHC 多路复制。[原始样本与 PMU](validation/dsv41/pypto-a3-shared-fp4-verify-20261201.json)

无 vLLM 对照的算子，以生产 PyPTO 入口和相同精度做 A/B。按同设备和相同 shape 计算有效工作与流量下界，再用 PMU 区分 Vector、Cube、MTE 和同步。80% 仅作相同占比口径下的调查线索。遇到离散搬运时，核对生成代码、burst 和等待证据再决定是否需要 primitive 或编译器适配。设备诊断及干净计时分开采集。[FlashMLA 稀疏 Attention 实战](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md)

固定 Serving 矩阵保存 TTFT、ITL、吞吐、失败、逐 token 和实际冻结阶段 batch 直方图。HTTP 并发与 max-num-seqs 分开。当前 AR 和在线服务最多一条活跃序列，冻结模式支持最多四条。对应的性能边界和采样证据见[性能表](ORTHRUS_DSV41_PERFORMANCE_REPORT.md)。

## 2026-11-29 共享专家反向、短 Indexer 和 Verify 上传

- 共享专家 VJP 在两个梯度 Matmul 前一次性缩放输入，SwiGLU VJP 直接产出缩放后的 BF16 梯度。使用第 36/39 层 W8A8 权重，在容量 16/32 上与原版逐字节对照。另单卡直接比较 K tile 128/256，逐组见性能表。
- 短 C1A/C2A Indexer 在同一设备任务生成物理行、bias 和计数，省去对 Top-K 行号的回读和向量计数归约。覆盖 K8/K16/K32、空前缀、非连续物理页、混合长度与未分配页。
- Draft 与 Packed Verify 共用同一个会话上传池。每个 DP 的所有上传都完成后才复用 staging。两卡真实 DecodeInputs 注册缓冲区的上传完成时间有配对，整模吞吐另测。

[逐项性能表](ORTHRUS_DSV41_PERFORMANCE_REPORT.md) · [本轮样本](validation/dsv41/pypto-a3-index-shared-pool-20261129.json)

## 2026-11-29 Draft、Verify、在线反向与 Serving 同轮复测

Draft 短 Indexer 直接写最终行号，保留原长度和 bias 逻辑。配对覆盖 K8/16/32，C1A/C2A、容量 512、空历史和跨物理页。每组 5 次预热、50 对样本。Serving 将经校验的页表和可见长度直接写进注册输入镜像，K8/16/32 与容量 512/16384 的六组配对均逐字节一致，6 种位置各循环混合采样，每组 24 次预热、600 对样本。

反向测了 QKV Query RMS/RoPE 跳过无监督行，以及 Attention VJP 只派发有监督 query 的 cotangent 和 softmax。两项均用真实第 39 层权重构造输入，覆盖 K16/K32。对基线的有效梯度逐字节一致，FP64 参考门槛 3e-5 通过。两项阻塞耗时均无稳定改善。QKV 用一个局部 TP4 权重分片在单卡验证，真实 TP 交换速度未测。C2A 另重跑现有串行 Decode / Verify 前缀对照，29 个长度与页边界用例的 ring、FP4 payload、scale 和续跑输出通过零容差检查。

全部分项的当轮状态及前后时间见[性能日报](ORTHRUS_DSV41_PERFORMANCE_REPORT.md)。[本轮原始数据](validation/dsv41/pypto-a3-pipeline-sweep-20261129.json)

## 2026-11-29 Orthrus Draft FP4 历史解包

真实 PyPTO FP4 解包与稀疏 Attention 合并配对。111 910B3 单卡，K8/K16/K32，16 本地头，head dim 512，8 个物理页，Top-K 512，读取段 128，解包 tile 16。每组 5 次预热、60 次交替配对。离散选择逐 query 生成，页内连续用例打乱物理页顺序。设备窗口与阻塞调用分别统计。下表的选中行数是每个 query 的有效压缩行；混合用例为 0/1/127/128/129/256/385/511。

| 候选 | 块宽 | 布局 | 选中行数 | 基线设备 μs | 候选设备 μs | 设备变化 | 阻塞调用 ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 跳过整段填零 | K8 | 离散 | 0 | 73.60 | 71.21 | -3.25% | 17.837 → 17.919 |
| 跳过整段填零 | K8 | 离散 | 1 | 108.16 | 108.09 | -0.06% | 17.643 → 17.648 |
| 跳过整段填零 | K8 | 离散 | 73 | 99.54 | 99.38 | -0.16% | 17.735 → 17.748 |
| 跳过整段填零 | K8 | 离散 | 混合 0–511 | 94.72 | 94.57 | -0.16% | 17.667 → 17.656 |
| 跳过整段填零 | K8 | 离散 | 512 | 101.96 | 102.91 | +0.93% | 17.317 → 17.165 |
| 跳过整段填零 | K16 | 离散 | 0 | 91.74 | 88.08 | -3.99% | 17.079 → 17.117 |
| 跳过整段填零 | K16 | 离散 | 1 | 165.75 | 165.24 | -0.31% | 17.121 → 17.104 |
| 跳过整段填零 | K16 | 离散 | 73 | 146.42 | 147.12 | +0.48% | 16.951 → 16.938 |
| 跳过整段填零 | K16 | 离散 | 混合 0–511 | 135.45 | 135.51 | +0.04% | 16.895 → 16.886 |
| 跳过整段填零 | K16 | 离散 | 512 | 142.07 | 142.76 | +0.49% | 16.857 → 16.864 |
| 跳过整段填零 | K32 | 离散 | 0 | 127.76 | 119.99 | -6.08% | 17.740 → 17.747 |
| 跳过整段填零 | K32 | 离散 | 1 | 276.18 | 275.15 | -0.37% | 17.706 → 17.726 |
| 跳过整段填零 | K32 | 离散 | 73 | 238.00 | 238.18 | +0.08% | 17.720 → 17.693 |
| 跳过整段填零 | K32 | 离散 | 混合 0–511 | 216.33 | 214.87 | -0.67% | 17.369 → 17.719 |
| 跳过整段填零 | K32 | 离散 | 512 | 226.46 | 226.66 | +0.09% | 17.739 → 17.744 |
| 运行时检测连续 tile | K8 | 离散 | 0 | 73.72 | 73.85 | +0.18% | 19.984 → 20.041 |
| 运行时检测连续 tile | K8 | 离散 | 1 | 108.26 | 107.89 | -0.34% | 19.968 → 19.687 |
| 运行时检测连续 tile | K8 | 离散 | 73 | 98.06 | 97.94 | -0.12% | 19.516 → 19.502 |
| 运行时检测连续 tile | K8 | 离散 | 混合 0–511 | 95.56 | 97.01 | +1.52% | 19.505 → 19.517 |
| 运行时检测连续 tile | K8 | 离散 | 512 | 103.12 | 105.00 | +1.82% | 19.482 → 19.467 |
| 运行时检测连续 tile | K8 | 页内连续 | 73 | 98.02 | 97.36 | -0.67% | 19.382 → 19.415 |
| 运行时检测连续 tile | K8 | 页内连续 | 128 | 95.04 | 91.81 | -3.40% | 19.330 → 19.330 |
| 运行时检测连续 tile | K8 | 页内连续 | 512 | 103.53 | 102.23 | -1.26% | 19.344 → 19.335 |
| 运行时检测连续 tile | K16 | 离散 | 0 | 91.38 | 92.09 | +0.78% | 17.716 → 17.715 |
| 运行时检测连续 tile | K16 | 离散 | 1 | 165.90 | 165.06 | -0.51% | 17.476 → 17.484 |
| 运行时检测连续 tile | K16 | 离散 | 73 | 146.90 | 145.90 | -0.68% | 19.851 → 19.969 |
| 运行时检测连续 tile | K16 | 离散 | 混合 0–511 | 135.86 | 138.78 | +2.15% | 17.340 → 19.775 |
| 运行时检测连续 tile | K16 | 离散 | 512 | 143.07 | 145.66 | +1.81% | 19.731 → 18.007 |
| 运行时检测连续 tile | K16 | 页内连续 | 73 | 145.52 | 146.50 | +0.67% | 17.265 → 17.285 |
| 运行时检测连续 tile | K16 | 页内连续 | 128 | 136.36 | 131.26 | -3.74% | 19.931 → 19.948 |
| 运行时检测连续 tile | K16 | 页内连续 | 512 | 144.28 | 138.58 | -3.95% | 17.520 → 17.502 |
| 运行时检测连续 tile | K32 | 离散 | 0 | 127.39 | 127.55 | +0.13% | 24.691 → 24.727 |
| 运行时检测连续 tile | K32 | 离散 | 1 | 276.96 | 277.05 | +0.03% | 24.265 → 24.262 |
| 运行时检测连续 tile | K32 | 离散 | 73 | 238.97 | 239.39 | +0.18% | 24.264 → 24.213 |
| 运行时检测连续 tile | K32 | 离散 | 混合 0–511 | 217.49 | 220.25 | +1.27% | 25.255 → 25.274 |
| 运行时检测连续 tile | K32 | 离散 | 512 | 228.66 | 231.64 | +1.30% | 25.130 → 25.103 |
| 运行时检测连续 tile | K32 | 页内连续 | 73 | 239.37 | 238.29 | -0.45% | 25.128 → 25.138 |
| 运行时检测连续 tile | K32 | 页内连续 | 128 | 218.18 | 207.95 | -4.69% | 24.047 → 24.012 |
| 运行时检测连续 tile | K32 | 页内连续 | 512 | 230.96 | 222.20 | -3.79% | 24.216 → 24.204 |
| 短 Indexer 已知顺序 | K8 | 页内连续 | 0 | 73.05 | 72.73 | -0.44% | 21.165 → 21.102 |
| 短 Indexer 已知顺序 | K8 | 页内连续 | 1 | 108.59 | 107.92 | -0.62% | 21.216 → 21.215 |
| 短 Indexer 已知顺序 | K8 | 页内连续 | 73 | 98.81 | 98.33 | -0.49% | 21.227 → 21.231 |
| 短 Indexer 已知顺序 | K8 | 页内连续 | 混合 0–511 | 95.98 | 92.28 | -3.85% | 21.242 → 21.213 |
| 短 Indexer 已知顺序 | K8 | 页内连续 | 512 | 102.22 | 98.49 | -3.65% | 21.153 → 21.167 |
| 短 Indexer 已知顺序 | K16 | 页内连续 | 0 | 92.13 | 91.23 | -0.98% | 26.452 → 26.382 |
| 短 Indexer 已知顺序 | K16 | 页内连续 | 1 | 165.80 | 165.93 | +0.08% | 25.917 → 25.998 |
| 短 Indexer 已知顺序 | K16 | 页内连续 | 73 | 147.01 | 147.43 | +0.29% | 25.597 → 25.617 |
| 短 Indexer 已知顺序 | K16 | 页内连续 | 混合 0–511 | 139.48 | 132.24 | -5.19% | 26.607 → 26.602 |
| 短 Indexer 已知顺序 | K16 | 页内连续 | 512 | 144.35 | 135.90 | -5.85% | 26.827 → 26.782 |
| 短 Indexer 已知顺序 | K32 | 页内连续 | 0 | 125.85 | 125.59 | -0.21% | 22.631 → 22.579 |
| 短 Indexer 已知顺序 | K32 | 页内连续 | 1 | 277.35 | 277.74 | +0.14% | 22.668 → 22.637 |
| 短 Indexer 已知顺序 | K32 | 页内连续 | 73 | 239.78 | 239.98 | +0.08% | 23.128 → 23.012 |
| 短 Indexer 已知顺序 | K32 | 页内连续 | 混合 0–511 | 219.82 | 205.43 | -6.55% | 22.490 → 22.611 |
| 短 Indexer 已知顺序 | K32 | 页内连续 | 512 | 231.55 | 215.01 | -7.14% | 22.658 → 22.690 |

三轮输出与 LSE 均与各自基线逐字节一致，符合 Torch 参考门槛。第一轮以 NaN 初始化历史暂存，保留最后一个有效 128 行段的补零，只跳过完全不读的段。空历史有收益，常见有效历史收益不稳定。第二轮按 tile 检查连续性，连续输入收益伴随离散输入回退。

第三轮启用短 Indexer 的顺序契约。C1A/C2A 均枚举按逻辑页排列的前缀，16 行完整 tile 落在一张 128 行物理页内。按页内连续的源地址一次读完，部分 tile 继续逐行 gather。长 Top-K 图与在线反向沿用原读取。复跑使用 `benchmark_dsv41_a3_compressed_history.py`，按候选选择默认、`--dense-tiles` 或 `--ordered-prefix`。[逐轮样本](validation/dsv41/pypto-a3-fp4-history-20261129.json)

## 2026-11-29 在线梯度统计归约

Lib 9feedd8 每 64 行直接在向量 tile 内读取并填充，无需先往全局临时区写填充值再逐行覆写。按原有顺序计算部分范数和有限性标志。111 910B3 单卡用 FP32 部分和与二值标志，覆盖小尾块、64 行边界和三个真实投影的分组行数。每组预热 5 次、配对 60 次。

| 输入行数 | 输出组 | 基线设备 μs | 新版设备 μs | 设备延迟变化 | 阻塞调用 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 44.43 | 37.12 | -16.45% | 17.242 → 17.252 |
| 32 | 1 | 58.72 | 37.39 | -36.33% | 17.297 → 17.311 |
| 35 | 1 | 60.68 | 37.60 | -38.04% | 17.388 → 17.360 |
| 40 | 1 | 61.69 | 37.79 | -38.74% | 17.381 → 17.357 |
| 63 | 1 | 73.82 | 38.34 | -48.06% | 17.290 → 17.311 |
| 64 | 1 | 72.78 | 38.47 | -47.14% | 17.318 → 17.293 |
| 65 | 2 | 75.80 | 38.22 | -49.58% | 17.254 → 17.221 |
| 2048 | 32 | 95.46 | 47.55 | -50.19% | 22.809 → 22.820 |
| 2240 | 35 | 95.03 | 48.87 | -48.57% | 17.176 → 17.171 |
| 2560 | 40 | 99.37 | 48.88 | -50.81% | 22.765 → 22.753 |

有限数据的结果逐字节一致，NaN/Inf 和标志传播一致。对 Torch 的最大绝对差 1.53e-5。单卡运行 8,388,608 元素的 Adam 梯度准备图，暂存梯度逐字节一致，平方范数相对误差 1.99e-8。DP4/TP4/EP16 六种参数尺寸的梯度准备图通过编译。[逐轮计时](validation/dsv41/pypto-a3-gradient-reduce-fillpad-20261129.json)

## 2026-11-29 Draft 复用上传线程池

Lib 6ddcb8c 与 Serving d8568c5 在同一个服务会话中复用 TP 上传线程。继续用注册后的主机缓冲，同一 staging 镜像在全部 rank 上传完成后才可以被下一组覆写。注入单 rank 错误时同样等待同组传输退出。111 910B3 的两张空闲卡运行 L3，每组预热 8 次、配对 100 次。下表是线程派发到所有 H2D 拷贝完成的墙钟中位数。

| 块宽 | 上下文容量 | 每 rank B | 每轮建池 ms | 会话复用 ms | 延迟变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| K8 | 512 | 157184 | 1.024 | 0.648 | -36.71% |
| K8 | 16384 | 157184 | 1.073 | 0.891 | -16.93% |
| K16 | 512 | 157184 | 1.043 | 0.886 | -15.03% |
| K16 | 16384 | 157184 | 1.054 | 0.794 | -24.61% |
| K32 | 512 | 165376 | 1.067 | 0.836 | -21.66% |
| K32 | 16384 | 165376 | 1.056 | 0.807 | -23.65% |

所有目标图像逐字节一致。38 项宿主用例通过，覆盖多 DP 切换及失败时传输退出。EP16 的 K8 冻结和 K16 last-1 Draft 图均重新编译并验证了清单。两处四卡复验在设备初始化报 507899 和 507033，本次没有 TP4 实卡或整模吞吐数据。[逐轮计时](validation/dsv41/pypto-a3-draft-upload-pool-registered-20261129.json)

## 2026-11-29 Wo 反向共用梯度拆分

尝试将 Wo-B 和 Wo-A 的 FP32 梯度分别拆成一对 BF16 张量，供输入梯度和参数梯度复用，保持 Cube 累加顺序。111 910B3 单卡，Lib 23f45c5，真实 W8A8 checkpoint 第 39 层 BF16 Wo 权重，TP4 本地分片，16 头、隐藏 5120，Wo-A 每 rank 两组、rank 1024。梯度拆分 tile 256，NZ C0 16。每个 Case 预热 5 次，保留 50 次交替配对样本。下表是驻留阻塞调用中位数，梯度回读独立执行。

| 块宽 | 有效教师行 | 原版 ms | 候选 ms | 延迟变化 |
| --- | ---: | ---: | ---: | ---: |
| K16 | 1 | 20.820 | 20.646 | -0.83% |
| K16 | 7 | 20.788 | 20.664 | -0.60% |
| K16 | 16 | 21.431 | 21.162 | -1.26% |
| K32 | 1 | 24.687 | 24.796 | +0.44% |
| K32 | 7 | 24.375 | 24.416 | +0.17% |
| K32 | 32 | 25.913 | 25.475 | -1.69% |

每组的 dContext、dWo-A 和 dWo-B 与原版逐字节一致。对 FP64 的最大相对 L2 为 `3.50e-6` 以内，沿用 `2e-5` 门槛，无效 context 行全零。K16 和满宽 K32 中位数下降，K32 的 1/7 行略回退，保留原版。[原始样本](validation/dsv41/pypto-a3-wo-vjp-shared-cotangent-20261129.json)

## 2026-11-29 Draft SWA 与 Attention 反向对照

111 单卡 Ascend 910B3，CANN 9.0.0、PyPTO 2e31e0c、Simpler a5349f4、PTOAS 0.78，基线 Lib a3ccfa0。每对交替派发。原始报告保存逐次样本、随机种子、软件指纹、淘汰候选的源码补丁及精度指标。[原始数据](validation/dsv41/pypto-a3-attention-optimization-20261129.json)

### Draft SWA 前向

Lib 23f45c5 让 QK 与 PV 直接读取 FP8 解包后已补零的 BF16 滑窗，省去重复的清零与跨度处理。形状为 16 本地头、head dim 512、128 行窗口、8 个物理页。anchor 0、19、128、257 覆盖空历史、短历史、整页和跨非连续页。5 次预热后保留 60 次配对计时，输出和 LSE 与原实现零容差逐元素一致，改写未提交缓存行时输出保持一致。

| 块宽 | anchor 0 | anchor 19 | anchor 128 | anchor 257 |
| --- | ---: | ---: | ---: | ---: |
| K8 | 69.03 → 67.93 | 72.07 → 70.90 | 71.06 → 69.96 | 70.58 → 70.17 |
| K16 | 70.12 → 69.39 | 73.80 → 73.30 | 72.23 → 71.43 | 72.74 → 72.11 |
| K32 | 71.52 → 69.97 | 74.53 → 73.80 | 73.38 → 72.26 | 73.35 → 72.42 |

单位为设备窗口 μs。单次同步调用 15.59–17.22 ms，配对差异在 ±0.21% 内。与 Torch FP32 对照的最大绝对差为 `1.02e-5` 以内，按既有 `atol=1e-5, rtol=1.3e-6` 门槛通过。37 个宿主测试通过。K8 冻结及 K16 last-1 的 EP16 Draft 图已重编译，配置为上下文 512、每 DP 两个 slot。

### 双向 Attention 反向

K16/K32，16 本地头、head dim 512、滑窗容量 128、压缩历史容量 512、分块 128。使用真实 W8A8 模型第 39 层的投影与 sink 初始化 BF16 Draft，滑窗、选中的 KV 和上游梯度用固定种子生成。对 FP64 PyTorch autograd 的相对 L2 门槛为 `3e-5`，检查 dQ、共享 dKV 和 dSink。每组每版本 1 次预热和 40 次有效配对调用。耗时是含宿主同步的组合反向调用。

| 块宽 | 有效教师行 | 有效滑窗行 | 压缩选择 | 省临时 bias，ms | 历史 KV 整块复用，ms |
| --- | ---: | ---: | --- | ---: | ---: |
| K16 | 16 | 128 | 混合 0–512 | 29.020 → 29.015 | 17.232 → 17.227 |
| K16 | 7 | 73 | 混合 0–512 | 28.309 → 28.906 | 16.553 → 16.550 |
| K16 | 1 | 0 | 0 | 17.828 → 17.798 | 16.500 → 16.503 |
| K16 | 7 | 128 | 512 | 17.324 → 17.223 | 16.568 → 16.557 |
| K16 | 7 | 73 | 128 | 17.383 → 17.351 | 16.524 → 16.519 |
| K32 | 32 | 128 | 混合 0–512 | 27.426 → 27.370 | 26.708 → 26.625 |
| K32 | 7 | 73 | 混合 0–512 | 26.836 → 26.566 | 26.699 → 26.733 |
| K32 | 1 | 0 | 0 | 18.482 → 18.512 | 17.886 → 18.150 |
| K32 | 7 | 128 | 512 | 18.212 → 18.085 | 16.440 → 16.439 |
| K32 | 7 | 73 | 128 | 17.490 → 17.502 | 16.287 → 16.300 |

省临时 bias 的候选与基线逐位一致。历史 KV 整块复用改变了 Cube 累加分组，与基线最大绝对差为 `2.12e-8`，每个版本内部重复一致。两个候选与 FP64 对照的最大相对 L2 均为 `5.26e-6` 以内。两次试验各自计时和取基线，均未显示稳定收益，保留原反向。

复跑使用 `validate_dsv41_a3_prefix_cache.py --swa-baseline <a3ccfa0 的 attention_history.py> --trace-log <运行日志>`，每个 K 单独运行并将标准输出和错误流合并到该日志。反向使用 `validate_dsv41_pypto_packed_attention_vjp.py --a3-baseline <a3ccfa0 的 attention_vjp.py> --iterations 41`。重现整块 KV 试验时，从原始 JSON 取候选补丁并加入 `--allow-regrouping`，仍分别验证两个实现的精度和重放稳定性。

### W8A8 路由专家反向

把 down/gate/up 投影中重复的输入梯度缩放提前，供不同输出列块共享。111 单卡用真实第 39 层专家 0 和 247，容量 16，hidden 5120，intermediate 2304，矩阵 tile K128/N64。平分或偏斜路由的 EP 通信耗时留待独立对照。本次为单专家，计时包括局部前向重放和反向，每版本预热 5 次，保留 60 次交替样本。

| 专家 | 有效行 | 同步调用 ms | dInput / dRoute 相对 L2 |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 18.178 → 18.110 | 0.2323% / 0.0119% |
| 247 | 7 | 17.893 → 17.745 | 0.2299% / 0.2442% |
| 247 | 16 | 19.194 → 19.231 | 0.2203% / 0.1734% |

候选与原版的 dInput 和 dRoute 逐字节一致，低活跃行与零路由系数用例通过，Torch 对照沿用相对 L2 小于 0.6% 的既有门槛。1/7 行的变化不足 1%，满 16 行略慢，保留原实现。复跑使用 `validate_dsv41_pypto_packed_expert.py --a3-baseline <a3ccfa0 的 expert_vjp.py> --rounds 60 --warmup 5`，候选补丁和逐次样本见 [原始数据](validation/dsv41/pypto-a3-expert-vjp-scale-20261129.json)。

## 2026-11-29 在线反向与教师回读

111 Ascend 910B3，基线 Lib 6be1aa9，CANN 9.0.0、PyPTO 2e31e0c、Simpler a5349f4、PTOAS 0.78。每个配置 5 次预热、100 次配对计时，交替顺序。原始 JSON 保存版本、设备、逐次样本、输入配置和数值结果。

### 全词表 TV / Forward KL 反向

Lib c8f4dbe 先在各向量 lane 内累计跨 tile 的最大值，词表扫描结束后做一次横向归约。TV 还把学生和教师的归一化分母移出后续循环。输入为 FP32 16×129280，tile 1280，输出 BF16 梯度。每组的 loss 与梯度和基线精确相等，非活跃行全零。首行学生与教师相同，其余行含边界词及正负整体偏移。计时范围是单个驻留 loss 算子。

| Loss | 有效教师行 | 设备窗口 μs | 阻塞调用 ms | 相对 Torch FP64 的 loss / 梯度最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| TV | 1 | 900.87 → 700.76 | 17.955 → 17.733 | 0.00e+00 / 0.00e+00 |
| TV | 7 | 902.74 → 702.79 | 17.786 → 17.582 | 1.81e-08 / 1.24e-05 |
| TV | 15 | 904.79 → 705.16 | 17.784 → 17.561 | 1.64e-08 / 3.75e-06 |
| KL | 1 | 573.66 → 416.52 | 17.214 → 17.056 | 0.00e+00 / 3.11e-18 |
| KL | 7 | 575.58 → 418.19 | 17.223 → 17.017 | 1.27e-07 / 6.80e-05 |
| KL | 15 | 577.33 → 419.72 | 17.245 → 16.975 | 5.64e-08 / 2.77e-05 |

两卡 L3 用 Serving 的 PackedLoss 入口，按 owner 0→1→0 运行 1/7/15 行，最大梯度相对 L2 为 0.174%，loss 最大绝对差 5.58e-7。DP4/TP4/EP16 的两个 loss 入口通过编译。[单卡逐轮计时](validation/dsv41/pypto-a3-online-loss-reduction.json) · [两卡 L3](validation/dsv41/pypto-a3-online-loss-l3.json)

### Verify / 回退 Decode 教师回读

Lib a3ccfa0 复用 Worker 已注册的 logits 缓冲，回读后返回独立张量。后续 Verify 覆写共享缓冲时，先前捕获的教师数据仍可训练。单卡 L3，FP32 源 16×129280，在同一个 rank 使用相同的行偏移，覆盖非零偏移。计时含 D2H 与建立独立的宿主张量。每个样本在一整组采集后校验全部反馈块，内容逐字节一致。

| 分次回读行数 | 传输字节 | Torch 1 线程 ms | Torch 16 线程 ms |
| --- | ---: | ---: | ---: |
| 1 | 517,120 | 2.010 → 0.985 | 1.875 → 0.547 |
| 3 | 1,551,360 | 3.895 → 2.516 | 3.693 → 1.070 |
| 7 | 3,619,840 | 7.654 → 2.914 | 7.437 → 1.987 |
| 1+3+3 | 3,619,840 | 7.043 → 2.813 | 9.309 → 2.594 |
| 1+1+1+1+1+1+1 | 3,619,840 | 13.208 → 3.636 | 13.196 → 2.723 |
| 16 | 8,273,920 | 17.674 → 5.687 | 18.323 → 2.371 |

[每轮原始计时和精确行偏移](validation/dsv41/pypto-a3-teacher-readback-registered.json)

### 上一轮驻留缓冲的四卡复验

同一套 910B3 环境，使用四张卡复跑上一轮候选，5 次预热、100 次配对计时。Draft 镜像覆盖一个 TP4 组。回读对照用一或四个设备上的独立采样记录模拟多个 owner 顺序读取。输出均逐字节一致。两个实验各自计时，不含前向图。

| 实卡 | K | 历史容量 | 每 rank B | 临时缓冲＋每轮池 ms | 临时缓冲＋复用池 ms | 注册镜像＋每轮池 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 四卡 | 8 | 512 | 157184 | 4.061 | 3.292 | 1.683 |
| L3 四卡 | 8 | 16384 | 157184 | 3.957 | 3.211 | 1.637 |
| L3 四卡 | 16 | 512 | 157184 | 3.953 | 3.191 | 1.622 |
| L3 四卡 | 16 | 16384 | 157184 | 3.933 | 3.199 | 1.596 |
| L3 四卡 | 32 | 512 | 165376 | 4.005 | 3.291 | 1.613 |
| L3 四卡 | 32 | 16384 | 165376 | 4.073 | 3.511 | 1.695 |

[四卡 Draft 上传逐轮样本](validation/dsv41/pypto-a3-draft-upload-registered-l3-4card.json)

| owner 数 | 行/owner | B/owner | 临时缓冲 ms | 注册缓冲 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 32 | 0.938 | 0.222 |
| 4 | 1 | 32 | 4.038 | 0.793 |
| 1 | 7 | 224 | 0.974 | 0.228 |
| 4 | 7 | 224 | 3.668 | 0.758 |
| 1 | 8 | 256 | 0.948 | 0.213 |
| 4 | 8 | 256 | 3.703 | 0.744 |
| 1 | 16 | 512 | 0.986 | 0.221 |
| 4 | 16 | 512 | 3.644 | 0.744 |

[四卡采样回读逐轮样本](validation/dsv41/pypto-a3-sampled-readback-registered-l3-4card.json)

### 复跑

```bash
export PYTHONPATH="$LIB_ROOT${PYTHONPATH:+:$PYTHONPATH}"
SCRIPTS=online-speculation/scripts
KERNEL=models/deepseek_v4_1_flash_a3/orthrus_draft/online/loss_kernels.py
git -C "$LIB_ROOT" show 6be1aa9:"$KERNEL" > "$RESULTS/loss-baseline.py"
SIMPLER_DEVICE_STRACE_ENABLE=1 python "$SCRIPTS/benchmark_dsv41_a3_online_loss.py" \
  --baseline "$RESULTS/loss-baseline.py" --device 0 --output "$RESULTS/loss.json" \
  --trace-log "$RESULTS/loss.log" > "$RESULTS/loss.log" 2>&1
python "$SCRIPTS/benchmark_dsv41_a3_staging_pool.py" --teacher-readback --devices 0 \
  --output "$RESULTS/teacher-readback.json"
python "$SCRIPTS/benchmark_dsv41_a3_staging_pool.py" --registered-images --devices 0,1,2,3 \
  --output "$RESULTS/upload-tp4.json"
python "$SCRIPTS/benchmark_dsv41_a3_staging_pool.py" --sampled-readback --devices 0,1,2,3 \
  --output "$RESULTS/sample-read-tp4.json"
```

## 2026-11-28 分块和驻留缓冲实测

111 的 Ascend 910B3，CANN 9.0.0、driver 25.5.1、PyPTO 2e31e0c、Simpler a5349f4、PTOAS 0.78、PTO ISA 45435c0。各组预热 5 次，计时 100 次，轮换各实现的执行顺序。工具链与当前 Serving 的生产 pin 分别记录。

### Greedy 词表分块

Lib 5633e3f 的 tile 1280 对比 2560 和 5120。输入 FP32 16×129280，按实际活跃行计时。两种大 tile 都从尾部回移最后一个载入窗口，使读出的范围完全落在词表内。选用 5120，提交为 012554f。两种可编译的候选均和 Torch greedy ID、有限值标志精确相同。试验包含跨 tile 并列、同 lane 并列、FP32 极值、有符号零和非连续掩码中的 NaN/+Inf/−Inf。

| 活跃 logits 行 | 1280 设备 μs | 2560 设备 μs | 5120 设备 μs | 1280 阻塞 ms | 2560 阻塞 ms | 5120 阻塞 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 41.80 | 41.56 | 41.90 | 20.875 | 20.887 | 20.902 |
| 1 | 78.57 | 66.19 | 61.00 | 20.788 | 20.821 | 20.833 |
| 7 | 79.93 | 67.73 | 62.54 | 20.822 | 20.819 | 20.832 |
| 8 | 80.00 | 68.21 | 62.49 | 20.796 | 20.781 | 20.790 |
| 16 | 81.38 | 69.45 | 64.40 | 20.776 | 20.756 | 20.792 |

| 未采用的配置 | 结果 |
| --- | --- |
| 3232 词表 tile、4 个归约行 | PTOAS 拒绝 16 B 的列主布局，要求 32 B 对齐。未上设备 |
| 6464 词表 tile、8 个归约行 | 向量缓冲需 207,744 B，超过 188,416 B。未上设备 |

[逐轮样本、输入和源码 SHA256](validation/dsv41/pypto-a3-greedy-tile-sweep.json)

| 后续候选 | 配置与样本 | 前后耗时 | 精度与选择 |
| --- | --- | --- | --- |
| 基于 012554f，在循环内只保存 tile 偏移，循环后加 lane 索引 | 单卡 FP32 16×129280，tile 5120，归约 8 行，5+100 | 设备 μs 按有效行 0/1/7/8/16 为 41.68/61.08/62.30/62.58/64.11 → 41.63/59.13/59.81/60.31/61.81。阻塞约 20.4–20.9 ms | Torch ID 和标志通过。阻塞无一致收益，保留现状。[偏移候选](validation/dsv41/pypto-a3-greedy-deferred-offsets.json) |

使用最终 Lib 的两卡 L3 合成 logits 回放也通过。K8，接受 0/3/7，3 次预热、9 次检查样本，覆盖 Draft 或 Verify 的 6 个非有限值用例。[L3 回归](validation/dsv41/pypto-a3-tile5120-l3-correctness.json)

### Draft 驻留上传

基线是 Lib 5633e3f，采用 Lib 6be1aa9 与 Serving f9be762。父进程在创建 L3 worker 前注册普通 Draft 和在线采集使用的共享输入镜像。该方法沿用每轮线程池。对照计时从提交逐 rank 搬运到全部副本完成，编译、设备图执行和回读校验均在窗口外。实际镜像包括 embedding、Engram、RoPE、滑窗、C1A/C2A 页表与采样控制。每轮对每个参与 rank 回读整个镜像，逐字节相同。

| 实卡 / 配置 | K | 历史容量 | 每 rank B | 临时缓冲＋每轮线程池 ms | 临时缓冲＋复用池 ms | 注册镜像＋每轮线程池 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L3 四卡 | 8 | 512 | 157184 | 4.094 | 3.304 | 未测 |
| L3 四卡 | 8 | 16384 | 157184 | 4.189 | 3.314 | 未测 |
| L3 四卡 | 16 | 512 | 157184 | 4.205 | 3.620 | 未测 |
| L3 四卡 | 16 | 16384 | 157184 | 3.982 | 3.929 | 未测 |
| L3 四卡 | 32 | 512 | 165376 | 4.264 | 4.588 | 未测 |
| L3 四卡 | 32 | 16384 | 165376 | 4.240 | 3.788 | 未测 |
| L3 两卡 | 8 | 512 | 157184 | 2.433 | 1.917 | 1.084 |
| L3 两卡 | 8 | 16384 | 157184 | 2.373 | 2.260 | 1.066 |
| L3 两卡 | 16 | 512 | 157184 | 2.491 | 2.087 | 1.105 |
| L3 两卡 | 16 | 16384 | 157184 | 2.361 | 2.031 | 1.070 |
| L3 两卡 | 32 | 512 | 165376 | 2.320 | 1.811 | 1.022 |
| L3 两卡 | 32 | 16384 | 165376 | 2.238 | 1.776 | 1.005 |

单独复用线程池在四卡 K32／容量 512 出现退化，保留为试验记录。注册镜像四卡复验的 L3 worker 在设备初始化时返回 507899 / Resource_Busy，未取得候选数据。[四卡线程池](validation/dsv41/pypto-a3-draft-upload-pool-tp4.json) · [两卡注册镜像](validation/dsv41/pypto-a3-draft-upload-registered-l3-2card.json)

### Draft／Verify 采样记录回读

Lib 6be1aa9 复用一块预注册的宿主缓冲。每个 owner 顺序读取同一块缓冲并转出 token ID。对照使用两张 910B3 的 L3 worker，从 D2H 到主机提取结果计时，两个 owner 用不同数据验证覆盖次序。1、7、8、16 行的 token 和标记数据全量一致。

| owner 数 | 行/owner | B/owner | 临时缓冲 ms | 注册缓冲 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 32 | 0.836 | 0.227 |
| 2 | 1 | 32 | 1.691 | 0.420 |
| 1 | 7 | 224 | 0.836 | 0.233 |
| 2 | 7 | 224 | 1.855 | 0.437 |
| 1 | 8 | 256 | 0.882 | 0.225 |
| 2 | 8 | 256 | 1.812 | 0.417 |
| 1 | 16 | 512 | 0.873 | 0.226 |
| 2 | 16 | 512 | 1.762 | 0.431 |

[逐轮回读样本](validation/dsv41/pypto-a3-sampled-readback-registered-l3-2card.json)

### 复跑

在配套 A3 环境运行，设备按分配替换。输出使用新的文件名。

```bash
export PYTHONPATH="$LIB_ROOT${PYTHONPATH:+:$PYTHONPATH}"
SCRIPTS=online-speculation/scripts
KERNEL=models/deepseek_v4_1_flash_a3/lm_head.py
git -C "$LIB_ROOT" show 5633e3f:"$KERNEL" > "$RESULTS/lm-head-1280.py"
sed 's/GREEDY_VOCAB_TILE = 5120/GREEDY_VOCAB_TILE = 2560/' \
  "$LIB_ROOT/$KERNEL" > "$RESULTS/lm-head-2560.py"
SIMPLER_DEVICE_STRACE_ENABLE=1 python "$SCRIPTS/benchmark_dsv41_a3_greedy_sampler.py" \
  --baseline "$RESULTS/lm-head-1280.py" --masked-baseline \
  --variant "tile2560=$RESULTS/lm-head-2560.py" --device 0 \
  --output "$RESULTS/greedy-sweep.json" --trace-log "$RESULTS/greedy-sweep.log" \
  > "$RESULTS/greedy-sweep.log" 2>&1
python "$SCRIPTS/benchmark_dsv41_a3_staging_pool.py" --devices 0,1 --registered-images \
  --output "$RESULTS/upload.json"
python "$SCRIPTS/benchmark_dsv41_a3_staging_pool.py" --devices 0,1 --sampled-readback \
  --output "$RESULTS/readback.json"
```

## 早期 resident 与 1122 前向、Verify 和 Serving

| 算子或阶段 | 改动 | 配置与样本 | 配对耗时或流量 | 精度或状态检查 | 原始报告 |
| --- | --- | --- | --- | --- | --- |
| SWA＋压缩 Attention | 两次提交合并为一次 | 910B3 单卡，K32，16 本地头，anchor 31/129/257/1025，压缩率 1/2，5+50 对 | 单层同步 1.969–2.142→1.240–1.300 ms | 输出与 LSE 逐位一致 | [五组明细](validation/dsv41/pypto-joined-attention-910b3.json) |
| Draft 40 层使用合并 Attention | 333→257 次派发 | 单卡单 rank，K32，两个请求，anchor 257/129。原报告标注合成 head 与历史 | 历史文档记录三组交替中位数 956→853 ms，含回读和核对。未保存原计时样本 | 输出、交替重放及历史缓存逐位一致 | [集成检查](validation/dsv41/pypto-joined-attention-910b3.json) · [历史文档](ORTHRUS_DSV41_PYPTO.md) |
| SWA 控制与缓冲 | 省填零、跨层复用 mask 和页段、Indexer 完整覆写 | 单卡 K32 40 层。填零按历史 2049 的 1/2/4 请求。页段按 31/2049。Indexer 按 31/2049/8193/16351 | 含回读和核对。填零 501/910/1610→422/703/1248 ms，SWA 822→788 ms，Indexer 1353→1298 ms | 输出、KV 与交替重放逐位一致 | [历史记录](ORTHRUS_DSV41_PYPTO.md) |
| Wo-B 打包与 TP ReduceScatter | BF16 打包和转 FP32 融合 | 四卡 TP4，隐藏 5120，容量 128，有效 32/64/96/128，20 次 | 打包＋归约＋回写 12.34–12.93→7.31–7.89 ms | 回写逐位一致，40 层 W8A8 初始化 head 的归约对 FP32 误差 5.96e-8，历史不变 | [FP32 打包](validation/dsv41/pypto-draft-fp32-pack-910b3.json) |
| Draft 紧凑 TP 包 | 按实占行选择 16/32 行，融合还原与补零 | 四卡 TP4，容量 128，有效 0/32/64/96/128，隐藏 5120，15 次 | 打包＋归约＋回写按有效行 7.44→6.61、10.53→10.07、9.88→9.29、11.14→10.58、12.05→11.32 ms，每 rank 10→1.25/2.50 MiB | BF16 回写逐位一致，40 层真实初始化 head 的历史未改写 | [紧凑 TP](validation/dsv41/pypto-draft-compact-reduce-910b3.json) |
| Draft KV RMSNorm＋RoPE | 一次融合试验，未采用 | 四卡 K32 两请求，40 层同进程。另验 K8/K16 和 last-1 | 40 层同步 1.99→2.06 s | 40 层及 last-1 的 36 个梯度或边界张量逐位一致 | [融合试验](validation/dsv41/pypto-draft-kv-norm-rope-trial-910b3.json) |
| Draft Attention | FP8 滑窗解包＋双向 Attention 一次启动 | 单卡，K8/K16/K32，anchor 129，25 对 | 驻留阻塞 36.50/36.59/37.37→18.50/18.57/18.70 ms | 输出/LSE 逐元素相同，FP32 参考最大绝对差 3.40e-6 | [1122 SWA](validation/dsv41/pypto-1122-packed-attention-910b3.json) |
| Draft Indexer＋压缩 Attention | 复用设备 Top-K 并融合提交 | 单卡 15 组 K8/K16/K32，FP4 Top-512。另验 K8 及 8K/16K 历史 | 15 组驻留调用 36.45→18.60 ms，长历史耗时未记录 | 输出与 Top-K 逐位一致。FP64 最大误差 1.32e-5，长历史 1.64e-6 | [复跑入口](ORTHRUS_DSV41_PYPTO.md) |
| Draft 解包历史 | 按索引组保留 BF16 KV 供 Reuse 层使用 | 单卡 7 层，K16/K32，切换 Top-K 组与压缩源，K16 整图暂存 64 MiB/卡 | 设备窗口 K16 0.552→0.501 ms，K32 0.944→0.845 ms | 输出与 LSE 逐位一致 | [1122 原生调度](ORTHRUS_DSV41_PYPTO_CLUSTER.md) |
| Draft 块宽 | K32 与 K16，工作量不同 | 单卡 949a18d，第 0 层真实初始化权重，历史 1091，压缩率 1/2，15 次 | 按 scored/reuse/SWA。压缩率 1 的 K32 为 18.68/18.21/18.18 ms，K16 为 18.33/18.08/17.99 ms。压缩率 2 的 K32 为 18.56/18.55/18.31 ms，K16 为 18.61/18.19/17.97 ms | 12 组通过 CANN BF16 检查，最大相对 L2 0.189%，目标缓存一致 | [逐配置明细](validation/dsv41/pypto-1122-949a-draft-widths-910b3.json) |
| Verify 压缩索引与回滚 | 批量搬页并裁剪回滚区间 | 单卡，两种压缩率，2/128 页、8/16/32 活跃位，5 次。右栏为 128 页、32 位 | 单层读写 916.97–926.94→4.84–4.90 ms，备份 32.03 MiB→96.5–192.25 KiB | 索引、长 KV 和 C2A ring 还原逐位一致 | [逐配置](validation/dsv41/pypto-verify-compressed-cache-910b3.json) |
| Verify Indexer 层间复用 | L20 INT8 键及 FP16 scale 供 L24/28/32/36 共用 | 单卡，两个请求，32 个验证位置，历史 31/1025/8193 | 五层索引 78.10/86.19/91.13→51.08/55.37/55.65 ms | Top-K、控制及候选池分数逐位一致 | [复用对照](validation/dsv41/pypto-verify-index-reuse-910b3.json) |
| Verify/Accept Engram | Verify 延迟写历史，Accept 复用 verifier lookup | 宿主，前者四 rank 每 rank 128 页，后者单请求／四 DP，构造输入 | Verify 12.25→0.44 ms。Accept 5.61/33.88→2.76/7.79 ms | lookup、哈希、BF16 行及中断后历史一致 | [Verify](validation/dsv41/pypto-verify-engram-history.json) · [Accept](validation/dsv41/pypto-accept-engram-prefix.json) |
| Verify SWA 回滚 | 合并区间，只备份候选写入行，多 rank 并行 | 单卡 32 行跨非连续页。四卡另测 96 MiB 备份 | 单卡备份恢复 0.85→0.46 ms，918,400→32,768 B。四卡 50.16→16.21 ms | 正常和异常回滚后的缓存一致 | [历史记录](ORTHRUS_DSV41_GSM8K_ONLINE.md) |
| Draft 有限值检查 | rank 并行，页表每轮复用 | 单卡 K32 的 32 行检查 | 2.23→0.94 ms | 有限值及 NaN/Inf 判定相同 | [历史记录](ORTHRUS_DSV41_GSM8K_ONLINE.md) |
| Draft MoE 采集 | 按请求和后缀层留存激活 | 单卡，EP16 算子形状，4/8/16 有效行，原生 combine | 2.49–3.11→1.46–1.53 ms，省 240–960 KiB/slab | 输出及所需快照一致 | [采集结果](validation/dsv41/pypto-draft-expert-capture-910b3.json) |
| Draft/Verify 词表回读 | TP 设备归约，按需回读教师或学生 | 129280 词表，K32，7 行学生或首拒绝 1 行教师。覆盖双请求、1/31 行监督 | 四卡学生 17.90→7.00 ms，双请求 35.26→7.36 ms。两卡分批四 TP 教师 28.90→9.99 ms | 候选、接受 token 及反馈逐元素一致 | [学生](validation/dsv41/pypto-draft-student-readback-910b3.json) · [教师](validation/dsv41/pypto-verifier-teacher-readback-910b3.json) |
| Verify 短宽词表回读 | CPU 按 TP 分片取 greedy，训练行再拼词表 | 四卡，容量 16，8/16 Verify 行，1 教师行 | 回读及决策 6.57/11.43→4.13/4.76 ms | token、教师一致，覆盖并列、NaN/Inf | [短宽回读](validation/dsv41/pypto-verifier-short-greedy-910b3.json) |
| Verify 短宽调度 | 缩小目标 TP 输出归约容量 | 两卡 TP2，8 活跃位置，容量 128→16，隐藏 5120 | 打包、归约、转换 9.35→7.74 ms，每 rank 5,242,880→655,360 B | 回写一致，另单卡验证 1/2/8/16 行缓存、Attention、回滚 | [短宽结果](validation/dsv41/pypto-short-dispatch-910b3.json) |
| 1122 调度元数据 | DP 复用 K32 元数据，写盘合并文件 | 宿主四请求 K32 | 元数据 188→47 ms，证据校验 431→92 ms，19.6→0.71 MB | 字段一致 | [集群调度](ORTHRUS_DSV41_PYPTO_CLUSTER.md) |
| 1122 Draft 输入 | 两行 embedding 加五行 Engram | K16，每活跃 DP，宿主及本机两卡 | 构建打包 2.70→2.51 ms，控制通道小图 23.50→21.40 ms，448,000→177,664 B | 真实 W8A8 权重还原逐位一致 | [集群调度](ORTHRUS_DSV41_PYPTO_CLUSTER.md) |
| 1122 Prefill 输入 | 只发有效 embedding、Engram、滑窗行 | 节点 8，GSM8K 64 在线 +16 留出，四并发 20 批 | 中位 24.0→10.1 MB，耗时未记录 | 设备输入布局一致 | [集群调度](ORTHRUS_DSV41_PYPTO_CLUSTER.md) |
| 1122 同 DP 补空行 | Verify 余量派发同 DP 的其他 AR | 宿主两个 DP 各两请求，均生成 6 token，全部候选拒绝 | Decode 轮次 10→5，耗时未记录 | 输出逐 token 一致 | [集群调度](ORTHRUS_DSV41_PYPTO_CLUSTER.md) |
| 同机 TP 控制 | 去掉本机归约的控制往返 | 四卡 HCCL TP4，FP32 64×5120，35 次，基线 60d2369 | ReduceScatter 5.68→5.40 ms，AllGather 6.64→5.85 ms | 结果逐位一致 | [本机 TP 控制](validation/dsv41/pypto-local-tp-control-910b3.json) |
| TP 分片词表归约 | 在分片选 ID 后回读紧凑结果 | 单卡测每分片，K32，另测同 DP 64/96/128 行 | 32 行 3.62→1.07 ms，2,068,480→1,024 B。128 行 21.43→1.73 ms | token ID 一致，并列取最小 ID | [历史记录](ORTHRUS_DSV41_GSM8K_ONLINE.md) |

## 早期 resident 与 1122 在线反向、通信、更新

| 算子或阶段 | 改动 | 配置与样本 | 配对耗时 | 精度或状态检查 | 原始报告 |
| --- | --- | --- | --- | --- | --- |
| TV/KL 末端反向 | 一次补齐 logits、设备提取梯度分片、TP4 并行投影 | 167 四卡，K32、词表 129280，1/7 行监督 | 7 行 TV 149.58→91.66 ms、KL 141.99→88.55 ms。1 行 TV 135.88→79.85 ms | loss/TP 输入精确相同，末端梯度最大差 1.76e-5，基线有 BF16 归约波动 | [历史记录](ORTHRUS_DSV41_GSM8K_ONLINE.md) |
| TV/KL 教师工作区 | 设备输入按实际教师窗口分配，分片时补零 | 111 四卡，129280 词表，下游 K32，教师 1/7/31 行。右栏 7 行 | TV 43.85→40.84 ms、KL 41.48→36.80 ms。logits 上传 63.13→13.81 MiB | loss 和 TP 输入相同，梯度差处于 BF16 基线波动量级 | [窗口对照](validation/dsv41/pypto-online-loss-window-910b3.json) |
| 冻结 RMSNorm VJP 与 mHC 打包 | 各自用一次设备调用。末端路径复用 | 单卡 RMSNorm、mHC 32/128 行；另四卡 TP4、K32、7 行 TV/KL | RMSNorm 2.15–2.23→0.89–0.90 ms，mHC 7.01/26.72→1.01/0.86 ms。末端 TV 81.28→40.38 ms、KL 85.27→44.06 ms | 两个局部算子逐元素一致。末端梯度最大差 4.65e-5（1 行 TV） | [局部](validation/dsv41/pypto-frozen-norm-mhc-vjp-910b3.json) · [端到端阶段](validation/dsv41/pypto-terminal-vjp-910b3.json) |
| LM head 输入 VJP | 融合 owner 下发和局部反向 | 四卡 TP4，真实 W8A8 head，1/7 有效行，72 次/版本，词表 129280 | 热态 38.77–39.15→20.54–20.98 ms，含提交和 TP 通信 | 两版对 FP64 最大相对 L2 为 8.14e-7，无效行全零 | [TP LM head](validation/dsv41/pypto-1122-949a-packed-lm-head-vjp-910b3.json) |
| Teacher 快照试验 | 设备留存对比宿主回读 | 1122 单卡，129280 词表，7 行按 5+2 收集 | 采集＋TV loss 39.32→54.58 ms，省 7.24 MB 往返。未作为该路径默认 | loss 和 BF16 梯度逐元素一致，拒绝 3 种非有限值 | [快照对照](validation/dsv41/pypto-1122-949a-staged-teacher-910b3.json) |
| Teacher 有限值检查 | 宿主逐元素检查 → aminmax | 1122 单卡，7×129280，5+2 或七次单行收集 | 采集＋TV 39.24→34.86／60.69→56.26 ms。纯检查 2.73→0.72／2.60→0.64 ms | loss 和 BF16 梯度相同，NaN/Inf 拒绝行为一致 | [教师计时](validation/dsv41/pypto-1122-949a-teacher-check-910b3.json) |
| Teacher 宿主连续缓冲试验 | 分段块对比直接写一个缓冲 | 同上两次／七次 Verify，共 7 行 | 36.90→36.49／44.75→52.36 ms。七次 Verify 退化 | 采用试验同一套反馈检查 | [教师计时](validation/dsv41/pypto-1122-949a-teacher-check-910b3.json) |
| Frozen MoE 梯度合并 | 共享专家、路由专家及 router 多次加法融合，保留 BF16 边界 | 单卡，真实 W8A8 第 39 层与构造激活做阶段复测 | 加法 6.47→1.13 ms。EP 返回后 FFN 反向 31.06→25.40 ms | 梯度逐元素一致 | [融合对照](validation/dsv41/pypto-fused-moe-vjp-910b3.json) |
| 冻结 FFN 输入 VJP | 只对有源行的 rank 计算并并行下发 | 四卡，真实第 39 层，K32，4/2/1 个有效 rank | 168.43/156.55/148.13→87.99/56.36/36.54 ms | 梯度逐元素一致 | [按 owner 反向](validation/dsv41/pypto-frozen-ffn-owner-910b3.json) |
| Routed／shared 专家反量化 | 128 行 tile，保留 INT8 权重和 BF16 中间边界 | 单卡，16/32 行 routed，另测 shared；4 个 tile 对照 | Routed 1.67/1.70→1.36/1.38 ms，shared 1.24→1.17 ms | 梯度逐位一致，无效行全零 | [早期在线实现](ORTHRUS_DSV41_PYPTO_ONLINE_IMPLEMENTATION.md) |
| C1A rank 局部反向 | TP4 的本地投影 VJP 并行 | 四卡 W8A8 初始化第 39 层，K32、历史 257，共 8 项参数梯度 | 含本地提交 158.46→97.86 ms，TP 交换单独计时 | 各 rank 的输入和参数梯度一致 | [TP4 反向](validation/dsv41/pypto-c1a-ranks-910b3.json) |
| C1A Q/KV RMSNorm VJP | 重算系数与输入/参数梯度融合 | 单卡 K32、宽 512/1280、BF16/FP32 gamma，含近零输入，15 次 | 2.46–2.65→0.94–0.99 ms | 两类梯度逐元素一致 | [RMSNorm](validation/dsv41/pypto-c1a-rmsnorm-vjp-910b3.json) |
| C1A 投影梯度工作区 | 活跃输入 mask 复用、五项投影梯度覆盖写 | 四卡真实第 39 层、同一 capture | 并行→再融合 RMSNorm→再去清零 111.89→97.81→90.87 ms，TP4 预填 617→29 MiB | 梯度逐元素相同，覆盖写探针预置 NaN | [覆盖写](validation/dsv41/pypto-c1a-write-only-910b3.json) |
| C1A Softmax VJP | 合并反向和两份概率/分数块输出 | 单卡，历史 shape 见原报告 | 3.51→1.27 ms | score、sink 和两份块逐元素相同 | [历史记录](ORTHRUS_DSV41_GSM8K_ONLINE.md) |
| C1A TP 梯度布局 | 32 行紧凑包及 rank 局部恢复 | 四卡，K32，活跃 32/64/96/128，覆盖跨 SP rank | 通信加布局 40–41→17–18 ms，每 rank 11,796,480→2,949,120 B | 归约及恢复逐元素一致 | [TP 紧凑反向](validation/dsv41/pypto-c1a-tp4-compact-910b3.json) |
| Wo 输入 VJP | FP32 梯度拆成两份 BF16，按有效教师行跳过空矩阵块 | 单卡 K32 四组短反馈；另 K32/TP2、K16/TP4 | K32 同图少 0.2–1.8 ms，逐组前后数值见原报告 | 单卡最大相对 L2 2.24e-3→3.38e-6，四卡 3.54e-6 | [Wo VJP](validation/dsv41/pypto-1122-949a-packed-wo-input-vjp-910b3.json) |
| mHC FFN VJP | 复用归一化投影，省一次宽残差扫描 | K16/DP2/TP2 和单卡 K32，第 36/39 层，1/7/16/32 行 | 热态 17.87–19.02 ms，未记录配对基线 | 对 FP64 各非零梯度最大相对 L2 1.80e-7 | [mHC 反向](validation/dsv41/pypto-1122-949a-packed-ffn-mhc-vjp-910b3.json) |
| EP16 空路由 | 向量核直接生成全零包 | 双卡本地，32/192 行桶，EP16 形状 | 3.60/4.93→2.40/3.10 ms | 所有字段全零且逐位一致 | [空包](validation/dsv41/pypto-ep-empty-payload-910b3.json) |
| EP16 路由打包与恢复 | 整行搬运、一次写专家输入、按 slot 恢复 | 单卡，K32、192 路，基线 c2be3c5，另四卡 rank 并行 | pack 1.93→1.71、unpack 1.77→1.12、return pack 1.41→1.32、restore 9.16→0.83 ms。四卡集中源打包 10.21→5.97 ms | 路由与梯度最大绝对误差为 0 | [EP VJP](validation/dsv41/pypto-ep-vjp-optimization-910b3.json) |
| EP16 自适应桶 | 按各源与目的路由峰值挑 32/64/128/192 行 | 单卡 packed K32×Top-6；双卡通信复制补验 | 32 行桶 pack 1.91→0.96 ms，发送/接收载荷满桶的 1/6 | 四个桶的恢复梯度一致 | [小桶](validation/dsv41/pypto-ep-adaptive-width-910b3.json) |
| EP 专家解包和返回 | 只写消费的 16/32 行，源端并行 | 多源 K32、64/192 行桶，覆盖 16/17 行边界。另双卡源端 | unpack 1.28/1.34→1.25/1.27 ms。源端集中 3.34→1.30 ms，均匀 3.28→1.74 ms | 专家输入及恢复梯度一致 | [解包与回传](validation/dsv41/pypto-ep-expert-slab-and-restore-910b3.json) |
| EP all-to-all 接收 | 省去清零，直接保留接收缓存 | 四卡本地 HCCL，252,053,504 B 清零量 | 17.13→15.61 ms | 接收与后续 D2D 一致 | [EP 通信](validation/dsv41/pypto-ep-vjp-optimization-910b3.json) |
| TP/DP 梯度接收 | 直接写入目标驻留缓冲 | 四卡 HCCL，Attention 及 Wq-A，真实形状见原报告 | TP all-gather 3.02→2.37、reduce-scatter 3.71→2.75、all-reduce 9.72→3.95 ms。DP Wq-A 7.49→5.32 ms | 接收逐元素一致 | [在线通信](validation/dsv41/pypto-online-collective-910b3.json) |
| 非贡献 DP rank | 各形状复用 40 MiB 常驻只读零缓冲 | 四卡，八种真实梯度 shape，单贡献 rank/全零 | 单贡献 47.30–48.13→20.20–21.95 ms，全零 56.92→20.82 ms | 三组逐元素一致，热态零 H2D 和清零 | [DP 零缓冲](validation/dsv41/pypto-dp-zero-910b3.json) |
| 梯度统计与裁剪 | fuse 统计及归约，再按 rank 并行 | 单卡八种真实 shape。另两卡分批四逻辑 rank | 范数/有限性 17.03→7.25 ms。裁剪阶段 68.67→48.07 ms | 范数、有限性、裁剪系数及 NaN/Inf 拒绝一致 | [统计](validation/dsv41/pypto-gradient-stats-910b3.json) · [阶段对照](ORTHRUS_DSV41_GSM8K_ONLINE.md) |
| Adam 与权重发布 | Adam 写回转 BF16 融合，发布按 rank 并行 | 单卡 8192×1280；D2D 分别两卡 120 MiB/四卡 240 MiB | Adam 单调用 2.14→1.33 ms，四卡调度 11.64→9.16 ms。发布 28.69/56.04→15.59/16.92 ms | 三个 FP32 状态和 BF16 权重逐元素一致，发布零 H2D/D2H | [历史记录](ORTHRUS_DSV41_GSM8K_ONLINE.md) |
| 1122 Adam 合批 | 共有编译图的参数分批提交 | 同机两卡真实 L4/L3，七项小尺寸梯度，last-1/4 的派发次数校验 | 热态 145.5→135.2 ms。last-1 7→2 次、last-4 28→8 次 | FP32 参数与动量逐字节一致 | [集群优化器](ORTHRUS_DSV41_PYPTO_CLUSTER.md) |
| C1A 反向图重用 | 同形状层重用编译产物 | 四卡，last-2、K32，56→28 入口 | 冷态 212.09→104.80 s，热态两层 214.19→169.39 ms | 四卡全部梯度一致 | [跨层重用](validation/dsv41/pypto-c1a-last2-kernel-reuse-910b3.json) |
| C1A 跨进程缓存 | 复用二进制启动，计时从 capture 完成后开始 | 四卡，W8A8 初始化 head，last-2 和 last-1 两个实验 | 首次反向 last-2 105.84→1.73 s，last-1 100.64→1.34 s | 72/36 个边界与梯度张量逐位一致 | [last-2](validation/dsv41/pypto-online-jit-restart-910b3.json) · [last-1](validation/dsv41/pypto-last1-c1a-jit-910b3.json) |
| Draft 跨进程缓存 | 复用编译图，含本机 TP、排除加载权重 | 四卡，两个 K32 请求，40 层 draft Attention | 不用／空缓存／重启命中首轮 56.13/55.74/11.63 s，热态约 8 s | 输出和历史逐位一致，8 个入口命中 | [前向重启](validation/dsv41/pypto-draft-jit-restart-910b3.json) |
| 在线启动 ABI 缓存 | 缓存启动图，切换教师窗口只重编三个入口 | host 及三个模拟器校验，teacher 7→1 | 旧门禁 200.15 s、空缓存 210.65 s、重启 18.84 s，切换窗口 22.97 s | 三组专家模拟误差与基线一致 | [启动门禁](validation/dsv41/pypto-online-abi-cache.json) |

## 早期独立实现的基线与数值记录

这些行保留了新增算子首次实测的基线，供后续优化按原形状复跑。

| 算子 | 实现或测试形状 | 热态中位耗时 | 数值结果 | 明细 |
| --- | --- | --- | --- | --- |
| 早期双向 SWA | 单卡，K32，窗口 128，8 个头、维 512，9 组 anchor 0–8194 | 0.993–1.029 ms 含调度，同口径旧值未记录 | FP32 输出最大绝对差 5.84e-6，LSE 9.54e-7。输出 atol 1e-5、rtol 1.3e-6 | [SWA](validation/dsv41/pypto-swa-910b3.json) |
| 早期压缩 Attention | 单卡，K32、滑窗 128、8 头×512、Top-512，两压缩率 6 组 anchor 0–1025 | 1.099–1.131 ms 含调度，同口径旧值未记录 | FP32 输出最大绝对差 4.95e-6，LSE 9.54e-7 | [压缩路径](validation/dsv41/pypto-compressed-910b3.json) |
| QKV 前向 | 同一个 GEMM 执行 Q-A/KV，融合读取 RMSNorm/RoPE。单卡 K8/K16/K32，真实 L0/rank 0 与 L13/rank 3 | 同口径基线未记录 | 最大相对 L2 2.41e-4 | [QKV](validation/dsv41/pypto-1122-packed-qkv-910b3.json) |
| 压缩 Attention | FP8 SWA＋临时块＋FP4 历史，每 query 16 头共享解包，K8/K16/K32，0–512 选择 | 逐用例驻留数据见原报告 | FP32 最大绝对误差 3.94e-6，LSE 9.54e-7，缓存及元数据逐位一致 | [压缩历史](validation/dsv41/pypto-1122-packed-compressed-910b3.json) |
| Attention 到 Wo 子层 | 真实 W8A8 初始化 QKV/Wo，K8/K16/K32，SWA/C1A/C2A，L0 和 L13 | 逐用例驻留数据见原报告 | 18 组通过 CANN BF16，最大绝对误差 0.0099051、相对 BF16 L2 0.203%。套用 Wo 单测容差，完整路径有 66 个超差元素，单独 Wo 为 0 | [子层](validation/dsv41/pypto-1122-packed-draft-layer-910b3.json) |
| TV/KL | 双卡，129280 词表，教师 1/7 行 | 7 行 27–28 ms，含教师上传及标量回读 | 对 FP64 loss 最大绝对误差 6.23e-8、梯度最大相对 L2 0.188%，无效行全零 | [Loss](validation/dsv41/pypto-1122-949a-packed-online-loss-910b3.json) |
| Final RMSNorm 与 mHC collapse VJP | 四卡 TP4，真实 head/norm，1/7/16 行，重算 BF16 collapse | 17.93–18.55 ms，含独立提交 | 两个末端梯度对 FP64 最大相对 L2 1.51e-7 | [末端反向](validation/dsv41/pypto-1122-949a-packed-final-vjp-910b3.json) |
| FFN post-mHC VJP | 四卡，真实 L39 router，K16/last-1、K32/last-4 | 16.38–18.28 ms | FP64 最大相对 L2 1.03e-7，capture 后路由逐位一致 | [FFN post](validation/dsv41/pypto-1122-949a-packed-ffn-post-910b3.json) |
| MoE 梯度下发 | 合并两次 owner 下发，四卡 TP4，L39 真实路由，1/7/32 行，另验 DP2/TP2 owner 切换 | 拆分 38.60–88.63 ms，融合 21.66–44.08 ms，单项见原报告 | 包和元数据逐位一致 | [EP 派发](validation/dsv41/pypto-1122-949a-packed-ep-dispatch-910b3.json) |
| W8A8 Expert VJP | 单卡真实 L39 专家 0/247，1/7 行，分 tile 读 INT8，7 个热态样本 | 17.86/17.39 ms | 输入及路由系数梯度相对 FP32 最大 L2 0.2323%/0.2443%，填充零 | [专家反向](validation/dsv41/pypto-1122-949a-packed-expert-vjp-910b3.json) |
| 专家分组与返回 VJP | 四卡真实 L39 的 16 个专家，K8/TP4、K32/TP2，1/7/8/32 有效行 | 22.32–34.88 ms，含提交 | 两类梯度最大相对 L2 0.243%/0.262% | [分组回传](validation/dsv41/pypto-1122-949a-packed-ep-reverse-910b3.json) |
| Router VJP | 只重算 6 个专家 logit，单卡真实 L39、1/7 行 | 17.74–17.83 ms | FP64 最大相对 L2 1.27e-7 | [Router](validation/dsv41/pypto-1122-949a-packed-router-vjp-910b3.json) |
| 共享专家 VJP | INT8 NZ，当前 tile 转 BF16，单卡真实 L36/L39，1/7 行 | 19.57–19.66 ms | 对 FP32 最大相对 L2 0.2293%，无效行全零 | [共享专家](validation/dsv41/pypto-1122-949a-packed-shared-vjp-910b3.json) |
| FFN 输入梯度 | 汇合共享、路由梯度及 RMSNorm，四卡 K32/TP2、K8/TP4，K8 真权重 39 个专家 | 22.15–37.44 ms，含提交及 TP 返回 | 整链最大相对 L2 0.2703% | [输入梯度](validation/dsv41/pypto-1122-949a-packed-ffn-input-vjp-910b3.json) |
| Attention 采集 | 只在 owner 留存前向算出的输出，四卡 K32 | 无留存 41.91 ms，有留存 42.50 ms | 隐状态、混合系数及折叠输出逐位一致 | [前向留存](validation/dsv41/pypto-1122-949a-packed-attention-tape-910b3.json) |
| Attention post-mHC VJP | 四卡真实 L36/L39，K32/TP2 与 K16/TP4 | 配对优化基线未记录 | FP64 最大相对 L2 5.21e-7，TP 收到的 Wo 梯度逐位相同 | [Attention post](validation/dsv41/pypto-1122-949a-packed-attn-post-vjp-910b3.json) |
| Wo 参数 VJP | 留存逆 RoPE 后和 Wo-A 后 BF16 张量，真实 L39，K32 单 rank、K16/TP4 | 四卡 25.2–28.1 ms | 留存前后前向逐位一致。Wo-A、Wo-B、context 梯度最大相对 L2 3.55e-6/2.45e-6/3.34e-6 | [Wo 参数](validation/dsv41/pypto-1122-949a-packed-wo-training-910b3.json) |
| Attention VJP | 真实 L39 Q/KV，K16/K32 TP4，0–512 压缩选择，1/7/满块反馈，24 次 | 20.6–44.3 ms，含宿主提交 | Q、临时 KV、sink 最大相对 L2 5.77e-6/4.88e-6/3.91e-6，重复逐位一致 | [Attention VJP](validation/dsv41/pypto-1122-949a-packed-attention-vjp-910b3.json) |
| Attention VJP 驻留重放 | 一次调用解包历史再反向，四卡 K16/K32、SWA/C2A/C1A、7 教师行，每组 8 次 | 31.3–46.7 ms，含宿主绑定与历史解包 | FP64 最大相对 L2 3.84e-6，改写未提交位置后梯度逐位一致 | [驻留重放](validation/dsv41/pypto-1122-949a-packed-attention-replay-910b3.json) |
| Q/KV VJP | 八卡 DP2/TP4，真 L39，K16/K32、1/7/满块，owner 0→4→0，各 4 次 | 23.9–46.8 ms，含宿主绑定及 TP 汇总 | FP64 最大相对 L2 3.42e-6，重复逐位一致 | [Q/KV VJP](validation/dsv41/pypto-1122-949a-packed-qkv-vjp-910b3.json) |
| last-N 层间梯度 | 四卡 K16/K32，真实 L39 norm，last-1/2/4 顺序检查，每组 8 次 | Attention 输入 17.1–19.0 ms，前层 FFN post 16.6–18.6 ms | FP64 最大相对 L2 1.98e-7，未监督行梯度继续传播 | [层间边界](validation/dsv41/pypto-1122-949a-packed-suffix-boundary-910b3.json) |

各子层 BF16 校验及容差口径见 [1122 前后向算子记录](ORTHRUS_DSV41_PYPTO.md)。原始报告优先用于核对逐用例形状、权重、历史、误差和耗时。
