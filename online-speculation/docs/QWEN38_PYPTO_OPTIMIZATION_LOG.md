# Orthrus-Qwen3.8 PyPTO 性能与精度记录

记录 Orthrus 起草、验证、反馈和在线反向的实际对照。设备时间窗取最早任务开始至最晚任务结束，resident 调用还包含提交与同步，服务耗时再包含调度、输入和在线更新等开销。各表只在同一行内比较，原始记录含具体样本和运行时版本。TP2 在 OneServing `b99e118` 上验证，早期 TP1 记录使用其各自固定的版本。

每次优化新增一行，并附原始数据。须记录源码版本、设备/TP、dtype 与布局、物理行数和实际有效长度、历史长度/页/头维度、基线及候选配置、预热和重复次数、计时边界与中位数、参考实现与实际误差、缓存或状态检查、采用情况。不同形状分别记，端到端另记数据流/并发/头版本/采样/接受长度。历史记录缺字段时标明缺失。编译失败和负收益也留行。多形状算子有独立的 [CSV 明细][cases]，包含历史/块长、基线/候选、墙钟和设备窗、实测误差及样本数。空字段表示原始报告没有记录。

## 起草算子

下表为 A2 910B3，BF16 激活和参数，浮点归约依各原始记录。分页 Attention 表里的历史和有效块是两个独立长度。

| 轮次与算子 | 关键配置 | 改动及计时 | 精度与状态 | 采用情况与证据 |
| --- | --- | --- | --- | --- |
| 11-07 双向 Attention 融合 | TP1，本地 Q/KV=24/4，D256，物理 K32，历史 480，页16，上下文512，query tile16 | 分阶段 → 融合，设备窗 203.28 → 108.34 μs，单次 profile。13 个形状的 resident 范围 0.963–1.060 → 0.885–0.963 ms | 逐形状通过 Native 舍入参考及独立 SDPA，输入逐字节相同 | 保留 fused 对照。[逐形状报告][attn7] · [profile][profile7] |
| 11-07 历史与临时 KV 直读 L1 | 同上，query tile16 / 32 | fused → 分页16 → 分页32，设备窗 108.34 → 64.08 → 53.40 μs，单次 profile。resident 0.885–0.963 → 0.827–0.911 → 0.812–0.894 ms | 52 项含 NaN 无效输入，缓存只读，实际误差见逐形状报告 | 分页成为 TP2 接入路径。[逐形状报告][attn7] |
| 11-09 Attention 加宽 KV tile | TP1，Q/KV=24/4，D256，K32，页16，上下文512，query tile32，5 次设备采样 | KV span128 → 128/256。历史 0 时 28.24 → 27.16 μs，历史480 时 52.26 → 47.76 μs | 13 组前后共 26 项精度和只读检查 | 保留容量相关的分块。[原始记录][span] |
| 11-09 Attention 减小 KV tile / 双头读取 | 同批 K32 TP1，长历史 480 | 分别试 64 KV span 与两个 Q head 共用 KV，设备窗约升至 63–64 μs | 两项均通过原精度检查 | 保留原分块。双流水槽和更大双头 query tile 超 A2 Vector 内存。[实验记录][k9] |
| 11-09 GDN QKV 投影 | TP1，输入 `[32,5120]`，输出 `[32,10240]`，BF16，K512 归约 | 16+16 → K32，设备窗 134.72 → 73.48 μs | 与原生逐字节相同，Torch 误差见原始报告 | 采用 K32。[逐项报告][proj] |
| 11-09 GDN Z / A / B 投影 | TP1，输入 `[32,5120]`，Z=6144，A/B 每支物理宽128 | 16+16 → K32，设备窗 Z 86.18 → 45.88 μs，A 或 B 12.84 → 9.38 μs | 与原生逐字节相同 | 采用 K32。[逐项报告][proj] |
| 11-09 GDN O / Full Q、K、V 投影 | TP1，K32。GDN O=6144→5120，Full Q=5120→12288，K/V 分别=5120→1024 | 设备窗 GDN O 76.42 → 36.50 μs，Full Q 164.80 → 88.34 μs，单 K/V 18.10 → 11.52 μs | 与原生逐字节相同 | 采用 K32，宽投影 N128、小投影 N64，N256 超片上容量。[逐项报告][proj] |
| 11-09 共享 MLP 与输入 RMSNorm | TP1，K32，MLP 中间维17408，RMSNorm hidden5120 | gate/up 单路 230.50 → 115.70 μs，down 148.72 → 80.98 μs，RMSNorm 31.82 → 7.06 μs | MLP 与原生逐位相同。Norm 通过 Torch `rtol=.02, atol=.002` | 使用 K32 执行，权重仍共享。以上投影/Norm 各预热5次、墙钟50次，设备窗另采5次。[验证说明][gdn9] |
| 11-09 GDN 递推与 Q/K norm 融合 | TP1，packed `[32,10240]`，48 value heads，D128，历史 `[48,128,128]` FP32，非零初态 | 原生约 1073 μs → Vector 约 200 μs。value tile=16/32/64 分别约 327/231/201 μs | 宽度 1/7/16/17/31/32，零/非零初态，输出、临时最终状态及只读历史过检 | 保留 tile64。tile128 编译失败，仅输出候选收益约0.9% 未接入。[记录][k9] |
| 11-09 GDN 递推改布局与只写输出 | TP1，K32，48 heads，D128，value tile64，非零历史 | refactor / inline norm / V reshape 的 Vector32 设备窗分别 293.02 / 255.20 / 202.20 μs，各自原生约1067–1073 μs。去掉最终状态输出 200.50→198.74 μs | 三项有效输出最大绝对误差 0.0000610，历史输入逐字节不变。仅写输出候选未返回最终状态 | 选择布局与归一化合并，保留最终状态。[refactor][gnr] · [norm][gni] · [reshape][gnv] · [只写输出][gno] |
| 11-09 GDN 辅助算子 | TP1，K32，48 value heads，D128，case 0 的设备窗 | gate 9.18→2.46 μs，gated norm 加输出投影 288.32→50.64 μs，历史只读卷积 137.72→37.40 μs | 九组前后计18项，输出与原生逐字节相同，最大 Torch 误差见明细 | 使用融合 gate 和尾部计算以及历史只读卷积。[逐项][gnaux] |
| 11-19 GDN 卷积块内并行 | TP2 本地维5120，K32，单/双请求，kernel width4，读取三个历史激活，末层3次 profile | sequential → parallel128。单块 20.42 → 10.04 μs，双块 49.66 → 18.10 μs | 18 项逐位相同，Torch 最大绝对差0。真实 logits 审计与历史只读通过 | TP2 优化配置。[验证记录][conv] |
| 11-19 GDN 输入预取 | TP2 本地24 value heads，D128，K32，非零初态，value tile64 | sequential → 整块预取，两轮均无稳定收益。第二轮单块 127.56 → 127.44 μs，双块 187.30 → 187.50 μs | 共24项逐位相同，历史不变 | 不采用。tile128 普通/预取需264192/312832 B Vector 缓冲，超过188416 B。[实测及编译记录][prefetch] |
| 11-20 GDN 整块预计算 decay | 同类 TP2 递推，K32，单/双请求 | 126.38 → 129.36 μs / 185.62 → 191.72 μs，设备窗 | 12项逐位相同，目标状态不变 | 不采用。[实测记录][decay] |
| 11-21 GDN 跳过无效行 | TP2 本地24 heads，D128，K32 存储，双请求有效8/8，非零初态 | 补齐递推 → 有效行递推，resident 1.199 → 1.077 ms | 8组有效前缀逐位相同、尾部为零，Torch 最大 rel-L2 7.62e-5、最大绝对差 0.000244，目标状态不变 | 已有服务选项。[逐形状验证][width] |
| 11-27 Attention 跳过满历史 tile 清零 | TP2 本地 Q/KV=12/2，D256，页128，上下文512，物理 K32，query tile16 | 历史504 / 有效K8 时设备窗 40.94 → 37.51 μs，各2次。18种形状 resident 降幅中位0.07% | 全形状逐位相同，无效区域 NaN，历史不变 | 保留独立选项。[逐形状][nov27attn] · [profile][nov27prof] |
| 11-27 GDN 尾部批量清零 | TP2 本地24 value heads，D128，物理16/32行，非零历史，单/双请求，5/8组宽度 | 逐行清零 → 先清整块，再写有效行。resident 调用降幅中位0.41% / 0.37% | 候选逐位相同，Torch 误差和逐次时长可查 | 保留独立选项。[16行][gdn16] · [32行][gdn32] |
| 11-28 Attention 的短序列专用跨度 | TP2 本地Q/KV=12/2，D256，物理K32，query16，页128。512/1024总上下文，两种各9组，历史0–62，块宽2/8/32。预热5、计时24、设备窗各3 | score span128→64。空历史+K8 设备窗 26.04→19.90 / 28.50→21.26 μs。resident 各形状降幅中位 0.16% / 0.29% | 18个形状对旧路径最大差0，独立 SDPA 最大绝对差0.001953，页表/历史不变，有效区外注入 NaN | 候选保留在独立入口。512档历史62+2的设备窗 23.88→25.08 μs，serving 保留128起步。[512][short512] · [1024][short1024] |
| 11-28 短跨度补测紧凑块 | 512上下文，页128，物理块16、query16，其余同前组，历史0–62，逻辑块2/8/16 | 空历史+K8 设备窗 15.76→14.48 μs，历史62+2 为15.46→14.34 μs。9组 resident 降幅中位0.19% | 逐位相同，Torch SDPA 最大差0.001953，历史保持只读 | 继续保留原128起步。[紧凑块原始记录][short16] |
| 11-28 单请求投影按 M16 执行 | 单A2、TP2本地形状，输入BF16，物理行32→16。QKV=5120→5120，Full Q+gate=5120→6144，O=3072→5120，O 输出FP32。预热5、计时24、设备窗3次 | 设备窗 QKV 43.38→39.24 μs，Q 61.80→55.56 μs，O 26.98→24.92 μs。resident 分别945.89→940.96 / 964.76→954.72 / 1093.35→1073.96 μs | 前16行对 M32 最大差0，Torch误差逐组件记录，权重不变 | 复用基模的 M16 投影入口，作为可选紧凑模式。[逐项记录][proj16] |
| 11-29 TP2 GDN value 分块 | 单 A2 测真实 TP2 局部24 heads、D128、FP32初态，BF16投影/输出，物理16/32行。单/双请求，有效宽2/8/16/32。预热5、交错24次，代表形状设备窗另采3次 | value tile64→32。16行双请求8/8的设备窗57.46→81.28 μs，32行双请求32/32为185.54→265.72 μs。两种物理行的 resident 耗时中位分别增加0.57%/1.31% | 16组逐位相同，Torch 最大绝对差0.000244，历史逐位不变 | 保留64。[16行][tile29-16] · [32行][tile29-32] |
| 11-29 GDN 前缀并行回滚 | 单 A2、TP2 局部真实尺寸，32 slots、48 GDN层、24 heads、D128，conv BF16、递推FP32。覆盖1/2请求、空洞控制行和第1–4个接受位置。预热4、交错20次，设备窗另采3次 | 原生按层串行复制 → 按请求/层/head并行，递推 tile64。单请求 resident 1.417→1.076 ms，双请求1.636→1.275 ms，含空洞双请求1.706→1.375 ms。对应设备窗454.16→60.46 / 713.84→279.58 / 699.96→276.86 μs | 各请求恢复的卷积和递推状态逐位相同，快照和其他 slot 未改写 | 服务可选 `--verify-restore parallel`。[独立结果][restore29] |
| 11-29 回滚状态块调优 | 与前次回滚相同形状和验收条件，递推沿 value 维分别搬32/64/128行 | 32/64/128的 resident 单请求 1.099/1.083/1.067 ms，双请求 1.385/1.381/1.325 ms，带空洞双请求 1.462/1.434/1.436 ms | 三种分块在三组上均逐位匹配已接受前缀，快照和其他 slot 不变 | 64行接受完整服务复验，128行留独立对照。[分块对照][restore-tiles29] |
| 11-29 验证卷积省掉尾行快照 | 单 A2、物理16行、两请求卷积5120通道、4 taps，验证每请求1–4行，预热4、交错24次 | 快照模式1→2，保留严格前缀。双请求4/4的 resident 1.072→1.074 ms，四种长度整体无稳定优势 | 输出、正式卷积状态和需保留的快照逐位相同，尾行快照哨兵未被覆盖 | 仅保留固定版本补丁和复测入口。[同步调用记录][conv29] |

## 反馈、训练与发布

| 轮次与算子 | 关键配置 | 改动及计时 | 精度与状态 | 采用情况与证据 |
| --- | --- | --- | --- | --- |
| 11-11 训练计算与反馈传输 | 两个独立 NPU worker，1次预热和3次计时，真实冻结反馈 | 原路径 → 前缀 → 组合优化。last-1: 1.631 → 1.356 → 0.520 s。last-4: 5.252 → 4.931 → 1.504 s | optimizer 状态和 loss 完全相同 | 历史执行路径。[完整对照][upd11] |
| 11-19 全词表 TV/KL 与 logits 梯度 | 单 A2，词表248320，物理32行，7个监督位置，tile512→2560，真实权重及合成输入 | 完整 last-1 训练图 TV 37.317 → 34.102 ms，KL 35.946 → 33.757 ms。last-4 TV 102.932 → 100.853 ms，KL 102.309 → 100.637 ms | last-1 max 梯度 rel-L2 0.00198/0.00104，logits 逐位相同。last-4 梯度和 logits 逐位相同，33组非零梯度 | 采用大 tile。[last-1][tv1] · [last-4][tv4] |
| 11-19 last-1 合并训练图 | A2，真实权重及模型形状，合成 hidden/history/teacher，各8次 | 3次 HOST 入口 → 一次。full 41.15 → 38.36 ms，norms 37.88 → 35.06 ms，output_norms 37.56 → 34.75 ms | logits、loss、所选梯度逐位相同，TV 对过 Torch | last-1 使用单入口，last-4 有界分段。[训练提交对照][online] |
| 11-19 权重发布布局 | A2，真实 step160，TP2 目标布局，CPU 与设备排布，含 D2H | last-1 full 150.41 → 20.90 ms，output_norms 52.58 → 7.33 ms，norms 0.42 → 1.18 ms。last-4 795.41 → 81.69 ms，8对样本 | bank 逐位相同，last-4 15个 bank 源缓冲不变 | full 有设备选项，小更新路径保留 CPU。该数不含 H2D 到两个服务 rank。[发布对照][online] |
| 11-20 反馈共享缓冲 | 单 A2 两个 BF16 词表分片（124160/片），CPU 1线程。有效行1/3/4，含 D2H、CPU 处理、H2D | 临时 buffer → 预注册。温度1为 3.356→0.742 / 8.720→1.746 / 10.869→2.132 ms，温度1/16为 8.184→4.786 / 20.652→15.032 / 29.606→22.277 ms | 教师行逐位相同，尾部边界、第二 slot、旧快照不变 | 采用。[原始 DMA 记录][feedback] |
| 11-20 教师缩放搬到 NPU | 单 A2，私有 BF16 教师行，1–4有效行，温度 1 / 1/4 / 1/16，预热4、20次交错 | 4行温度1/4: 22.60 → 5.31 ms，1/16: 21.60 → 5.97 ms，含传输 | 12组有效行与 CPU 逐位相同，其他教师行保持不变。真实两卡发布哈希一致 | 设备缩放选项。[逐形状记录][teacher] |
| 11-19 至 11-21 梯度有限性与范数 | A2，FP32，扁平 last-1/4 分别 104861696 / 454946816 元素，含分级归约和检查 | 串联 → 一次 HOST。last-1 5.954 → 2.441 ms，last-4 11.270 → 7.025 ms | 各中间归约逐位相同，NaN/±Inf/平方溢出正确拦截 | TP2 采用，保留 Adam 前后两次检查。[原始记录][statistics] |
| 11-21 缩短 last-1 训练物理行 | 真实27B参数及 248320 词表，K8/16，历史0/127/496，监督7/3/15，各8次 | 早期 16行全图 36.09→80.96 ms。逐项定位 LM input VJP 32→16行从8.673→67.118 ms。重做长词表分块后，TV 整图32→16行 35.368→28.657 ms（历史0、K8），其余形状看明细 | 六组活跃 logits、六个参数梯度逐位相同，输入不变 | 16行用于显式 last-1 配置。[早期反例][rows259] · [组件][linear262] · [修复后6组][rows263] |
| 11-27 权重直写 | TP2 真实 last-1/4，尝试从渲染缓冲直发 | last-1 条件表达式、last-4 INT32/INDEX 编译失败 | 无真机数值。跨 rank 访问及后续版本的隔离待验证 | 未接入。[记录][nov27] |
| 11-27 权重梯度 dW 任务分组 | 单 A2，BF16 输入、FP32 输出，物理32行和8个有效梯度位置。Q `12288×32×5120`，K/V `1024×32×5120`，O `5120×32×6144` | group16 → 24 → 32，Q 1.880→1.741→1.720 ms，K/V 1.001→1.010→0.988 ms，O 1.357→1.304→1.292 ms。group4/8 更慢。合并 last-1 图 K8/K32：33.66→33.52 / 33.66→33.38 ms | 独立 dW 与 Torch 逐位一致，合并图六个梯度及 logits/loss 逐位一致 | 保留复测，默认16。[小分组][dwsmall] · [大分组][dw] · [整图][graph] |

## Serving 对照

| 轮次 | 固定条件 | 改动与测量结果 | 功能及当前状态 |
| --- | --- | --- | --- |
| 11-05 参数预处理与驻留缓冲 | 同一 A2，真实测试 head，TP1，K32，固定前缀，CPU4线程 | 每轮读文件转换/528次分配释放 → 启动准备并复用缓冲，起草56.63→2.70 s，基线2次、候选3次。独立按层→打包 H2D 2.00→1.92 s，各3轮 | 31×248320 logits 和候选一致，历史事务通过 历史TP1路径。含每轮流式上传14.5 GB。[原始说明][portbase] |
| 11-05 验证回读及 GDN 快照 | 真实27B TP1，K32，首拒/接受1再拒/全接受，24个交错事务 | 按行→批量回读，验证前向减少约70–80 ms。独立快照预注册：有拒绝约1.05–1.07→0.54–0.55 s，全接收0.65→0.38 s | 输出和已提交历史一致 历史TP1路径。快照缓冲用约310 MB主机内存。[原始说明][portbase] |
| 11-05 CPU 词表归约 | 31×248320 BF16 logits，CPU4线程，交错测量 | FP32临时量 → BF16 aminmax/max，选择中位59.62→17.19 ms | NaN/Inf、并列取首个及输出一致 历史TP1路径。[原始说明][portbase] |
| 11-07 四层下发、分页起草 | 真实 27B TP1，K32，单活动请求，上下文512 | 四层提交的同步调用从327.2→283.7 ms。早期单独替换分页核时完整起草 2.417→2.401 s，含约2.05 s 参数上传 | 对照均使用真实 head，读写缓存和 greedy 结果见原文。[分阶段记录][paged] |
| 11-09 完整 K32 组与 NUMA | 真实 27B TP1，K32，分页 Attention，单活动请求，greedy，六轮交错 | Vector GDN 四层组同步计算 0.255→0.131 s，含上传 1.221→1.097 s。独立比较 NUMA：head 上传 1.595→0.947 s，完整起草 1.740→1.094 s | 128个层级 HF 检查最大 rel-L2 0.321%。两项各用自己的基线。[K32、NUMA及来源][k32] |
| 11-10 至 11-11 验证早停 | TP1，真实 last-4 TV head，物理K32，4条 dev ×2，输出512 token | 一个16行 tile验证失败/EOS时不算后续 tile，验证/回放 81.57→57.98 s，610→440 次调用，吞吐4.30→5.39 tok/s | 请求逐 token 相同，平均接受1.252。[验收与证据][online] |
| 11-18 单/双起草合批 | 两张 A2 TP2，step160，8条 GSM8K ×64 token，greedy，并发2 | 两个请求分别起草 → 合并起草，174→88次调用，吞吐25.48→31.89 tok/s，同期 AR 29.32 tok/s | 逐 token 一致。[服务对照][port] |
| 11-21 双请求紧凑行 | TP2，历史容量128/128、256/128、256/256，K8/K16，按请求分别压紧 | 双请求的物理计算32+32→16+16，对外仍32+32。GSM384 完整探索同时改动了统计融合，不能提取单独吞吐收益 | 有效 logits 逐位一致，K8的8次更新轨迹和发布哈希一致，K16整模型也按AR逐token检查 已有服务选项。[完整报告][compact] |
| 11-27 CPU 批量解析及回滚缓冲 | 固定 OneServing，CPU 单线程，32/64物理行，分别7/14/62个有效候选，5组×400次 | CPU 解析 1.468→0.127 / 2.875→0.184 / 3.062→0.225 ms，只计解析 | 148组与原生结果及错误相同，真实 27B 更新轨迹相同。已采用。[CPU记录][packed] · [TP2实测][host] |
| 11-27 起草结果直接回读 | 两张 A2，32/64行、每 rank 词表124160，独立各80次。模型短流：8条 GSM8K ×32 token，TP2，step128，K8，greedy，last-1 | 独立调度加回读 3.45→1.85 / 3.74→2.27 ms。相对尚未优化前，在线组 draft 3.320→3.033 s，完整在线吞吐 22.23→23.10 tok/s，同期 AR 23.18→23.51 | 决策逐位相同，greedy 对 AR、接受及更新结果相同。已采用。[独立][shared] · [同卡实测][served] |
| 11-28 验证包独立测量 | 两张A2，本地词表124160，物理16行、有效8行，BF16 logits，FP32决策包。预热10次、计时80次 | 设备调用加独立回读 → 同调用返回。3.847→1.810 ms | 四组有效行布局的全包逐位相同，包括空行和跨请求布局 独立回读对照，不含模型前向。[原始记录][vp16] |
| 11-28 验证结果直接回读 | 同两张 A2，TP2，step128，8条 GSM8K ×32 token，并发2，K8，last-1 每16轮更新/每4步发布，验证最多4行/请求 | 目标验证直接返回决策包，省两次独立回读。固定 24.20→24.38，在线 23.10→23.45，AR 23.51→23.54 tok/s。新路径的在线决策解析累计12.32 ms / 56次目标验证调用，旧记录未拆出对应时间 | Greedy、133个接受候选、102轮、6次更新及1次发布与基线相同。采样和原生AR继续走各自原路径。已采用。结果是短流，真实路径共1177项 CPU 回归通过。[TP2实测][verify28] |
| 11-28 单请求紧凑行接回 | 同一双卡、同请求和同设置，逻辑宽8，物理32→16，只改变56次草稿调用中的10次单请求调用，双请求路径仍16+16 | 在线 draft 3.044→2.973 s，固定起草24.38→24.66，在线23.45→23.63，AR23.54→23.49 tok/s | 历史/输出仍遵循K32契约。Greedy、接受数、6次更新的非计时字段和一次发布均一致。67项相关 CPU 检查通过 用 `--compact-single-rows` 选择。数值来自同一对卡的独立短流。[真实 27B 记录][compact16] |
| 11-29 验证省掉尾行快照 | 同两张 A2，TP2，step128，8条 GSM8K ×32 token，并发2，K8，单/双紧凑行，last-1 每16轮更新、每4步发布 | 保持4格物理快照深度，只省写最后一个已提交状态。在线验证累计7.133→7.160 s，在线23.63→23.47，AR23.49→23.50 tok/s | Greedy、接受数、更新和发布轨迹一致。当前默认完整快照。[双卡记录][snap29] |
| 11-29 并行回滚接回服务 | 同一双卡短流及配置，保留原生快照，回滚 tile64 | 在线累计回滚 106.24→84.16 ms（−20.8%），固定组 106.10→83.85 ms。AR / 固定 / 在线吞吐各为 23.49→23.60 / 24.66→24.71 / 23.63→23.59 tok/s | Greedy、133个接受候选、102轮、6次更新及1次发布一致。全套 CPU 1185 项通过。保留可选路径，默认原生。[双卡记录][serving-restore29] |
| 11-29 并行回滚随机采样复验 | 同两张 A2，27B TP2，step128，8 条 GSM8K ×32 token，并发 2，K8，每轮最多 7 个候选，temperature=1，原生快照，last-1 每 16 轮更新、每 4 步发布 | AR / 固定 / 在线为 16.10 / 10.12 / 9.85 tok/s。在线组累计回滚 129.34 ms，起草采样及随机校验共 14.39 s | 在线组经历 103 轮拒绝，完成 6 次更新、1 次发布，继续完成留出请求。181 项相关 CPU 检查通过。该短流用于复验并行回滚在采样模式下的功能。[采样记录][serving-restore-t129] |
| 11-29 原生 MTP3 与 Orthrus 同机对照 | 双 A2 TP2，24 道 GSM8K，每题 96 token，并发 2，temperature=1、top-p 0.95、top-k 20。Orthrus 用 K8，起点 step128。另在 167 对照离线全 64 层冻结 head | 61 的 AR / MTP3 / 固定 / 在线分别为 7.67 / 4.65 / 4.68 / 4.66 tok/s。167 的 AR / MTP3 / 全层冻结为 8.23 / 5.29 / 4.81 tok/s。Orthrus 的采样及随机校验占 83%–84% | 61 的在线组完成 61 次更新和 15 次发布。167 已验证 TP4 训练导出重分片后在 TP2 冻结运行。各组均生成 2304 个 token。161 项 CPU 回归通过。[完整记录][mtp29] |
| 11-29 原生 MTP3 与 Orthrus greedy 复测 | 同两台、同卡、同 24 道 GSM8K、同 head，把采样切到 temperature=0。各组 2304 个输出 token | 61 的 AR / MTP3 / 固定 / 在线为 30.41 / 41.31 / 33.16 / 31.30 tok/s。167 的 AR / MTP3 / 全层短训冻结为 30.19 / 44.28 / 31.27 tok/s | 所有投机组均逐 token 匹配同机 AR。在线 59 次更新、14 次发布，相关 CPU 回归 73 项通过。[Greedy 记录][mtp29] |
| 11-29 全 64 层训练达到平台期后复测 | GSM8K 训练集上 TP4 蒸馏，固定 48 个独立验证位置，K32。停止于 1216 步，冻结第 960 步 head。167 的双 A2 TP2、相同 24 道测试题，每题 96 token，并发 2，greedy | AR / MTP3 / Orthrus 为 30.69 / 41.24 / 37.29 tok/s，Orthrus 较本轮 AR 快 21.50%，较 MTP3 慢 9.59%。Orthrus 测速接受数从短训时的 1.12 增至 1.85 个/轮 | 主模型权重指纹一致，两组投机输出均逐 token 匹配 AR，训练和测速设备已释放。[全层训练与复测][mtp29] |
| 11-29 候选数量和验证分块 | 相同 K8、同第 960 步 head，27B BF16 TP2，24 道 GSM8K ×96 token，并发 2，greedy | 7 候选/4 验证行至 3 候选/4 验证行，验证调用 471→427，吞吐 35.96→37.17 tok/s。2 验证行增加目标调用并降低吞吐 | 4 组完整输出均匹配同轮 AR。[扫描][mtp29] |
| 11-30 续训宽度同服务对齐 | 原训练集，TP4，K8、128-token 窗口，192 步、LR 1e-5；原双卡同题复测 | K8 留出接受数 1.94→2.54 个/轮。3 候选 39.66 tok/s，AR 30.61，MTP3 42.94 | 64 层有梯度，目标权重不变，greedy 逐 token 一致，9 项相关 CPU 回归通过。[续训与冻结测速][mtp29] |
| 11-30 双请求 K8 压紧 | 167 的 0、1 卡，TP2，K8，候选 3、验证 4，BF16；物理 16+16 行压为 8+8，Attention 内补齐，3 组历史容量 128/256 | 起草 21.85→20.30 s，验证 35.32→35.34 s，吞吐 39.20→40.25 tok/s。MTP3 41.00 | 18 个候选位置 logits 位相同，全部输出匹配 AR。18 项 CPU 检查及三个 draft 入口编译通过。[精度与耗时][mtp29] |
| 11-30 主模型生成数据蒸馏及组合复测 | 128 道独立 GSM8K train 题的 greedy 续写，TP4、K8、LR 1e-5，选第 64 步。167 的 0、1 卡同题 TP2，K8 3 候选、验证 4 | 留出接受数 2.54→2.75。组合版起草 19.21 s，验证 34.21 s，吞吐 41.94 tok/s。同轮 AR 30.39，MTP3 43.20 | 主模型权重指纹一致，全部 2304 个输出 token 逐位一致。[生成数据、训练及组合复测][mtp29] |
| 11-30 K4 起草及 3 候选等预算复测 | 同一生成数据 head，逻辑 K4，压紧物理 8+8 行，BF16、TP2、并发 2。两组各 24 道 GSM8K ×96 token、greedy | 原题 42.12 对 MTP3 41.29 tok/s，另一组 41.83 对 39.84 tok/s，分别快 2.01% 和 5.00% | 起草形状与候选数分别记录。每组内使用同一对 A2，输出逐 token 一致。[两组实测][mtp29] |
| 11-30 扩充生成数据后 K8 对照 | 384 条生成续写，TP4、K8、192 步、LR 3e-6。167 的 0、1 卡 TP2，24 道 GSM8K ×96 token、并发 2、greedy | AR 30.93、MTP3 44.04。Orthrus 物理 8+8 行时，3 候选为 44.12，7 候选为 41.35 tok/s；验证调用 370 / 473 次 | 五种测试配置及 AR 输出逐 token 相同。相对 MTP3 的 +0.19% 只表明本轮基本持平。[扩训和精度记录][mtp29] |

## 和 DSpark 的接入边界

DSpark 从服务配置选定模型与 drafter，runner 将请求降低到明确的缓存及 kernel ABI，并在 prefill 结束、提交、拒绝、释放时管理 drafter 状态。它同时提供 ABI/状态单测与真实 HTTP 回归。这些接口划分和验收方式值得沿用。[PyPTO Serving DSpark 内部设计](https://www.pypto.ai/pypto-serving/models/deepseek-v4/dspark-internals/)

Orthrus 已有 head 校验、原生 AR、目标 KV/GDN 历史只读起草、候选分段验证和回滚，参数发布在请求安全边界。当前接入成熟度是固定 OneServing 版本的 runner 适配，仍引用其内部 scratch、布局、缓存和 dispatch 协议。把候选回读的分工进一步收敛到显式扩展点、将 head 和 runner 的启动检查整合到公共配置入口、为组合配置保留 HTTP 与真实 NPU 回归，能够减少基模升级时的耦合。DSpark 的私有 draft KV 与 Markov 采样属于 DSpark 模型契约，Orthrus 继续用目标模型历史和自己的 draft/head 计算。[Orthrus TP2 适配](QWEN38_PYPTO_PORT.md)

[attn7]: validation/pypto-qwen38/paged-attention-20261107/component.json
[profile7]: validation/pypto-qwen38/paged-attention-20261107/profile-summary.json
[span]: validation/pypto-qwen38/kernel-optimization-20261109/attn-span256.json
[k9]: validation/pypto-qwen38/kernel-optimization-20261109/README.md
[proj]: validation/pypto-qwen38/projection-kernels-20261109/projection32-release.json
[gdn9]: QWEN38_PYPTO_GDN_KERNEL_TASK.md
[conv]: validation/pypto-qwen38/online-datasets-20261119/convolution/validation-summary.json
[prefetch]: validation/pypto-qwen38/online-datasets-20261119/recurrence/validation-summary.json
[decay]: validation/pypto-qwen38/online-datasets-20261119/recurrence/decay-precompute131-summary.json
[nov27attn]: validation/pypto-qwen38/optimization-20261127/device.json
[nov27prof]: validation/pypto-qwen38/optimization-20261127/profile.json
[gdn16]: validation/pypto-qwen38/optimization-20261127/gdn-rows16.json
[gdn32]: validation/pypto-qwen38/optimization-20261127/gdn-rows32.json
[upd11]: validation/pypto-qwen38/update-performance-20261111/summary.json
[tv1]: validation/pypto-qwen38/online-datasets-20261119/loss-tiles/summary.json
[tv4]: validation/pypto-qwen38/online-datasets-20261119/loss-tiles/last4-summary.json
[statistics]: validation/pypto-qwen38/online-datasets-20261119/statistics214/summary.json
[feedback]: validation/pypto-qwen38/online-datasets-20261119/feedback141/189.1.227.167/feedback-dma141/report.json
[teacher]: validation/pypto-qwen38/online-datasets-20261119/teacher142/159.138.5.111/teacher-device142/report.json
[nov27]: validation/pypto-qwen38/optimization-20261127/README.md
[dwsmall]: validation/pypto-qwen38/optimization-20261127/training-dw.json
[dw]: validation/pypto-qwen38/optimization-20261127/training-dw-wide.json
[graph]: validation/pypto-qwen38/optimization-20261127/training-suffix-tasks.json
[paged]: QWEN38_PYPTO_PAGED_VALIDATION.md
[k32]: validation/pypto-qwen38/k32-integration-20261109/README.md
[online]: QWEN38_PYPTO_ONLINE_STUDY.md
[port]: QWEN38_PYPTO_PORT.md#oneserving-tp2-双请求起草
[packed]: validation/pypto-qwen38/optimization-20261127/packed-draft-decisions.json
[host]: validation/pypto-qwen38/optimization-20261127/serving-host-merge.json
[shared]: validation/pypto-qwen38/optimization-20261127/shared-output.json
[served]: validation/pypto-qwen38/optimization-20261127/serving-shared-output.json
[cases]: validation/pypto-qwen38/kernel-cases.csv
[width]: QWEN38_PYPTO_DRAFT_WIDTH.md#执行与正确性
[portbase]: QWEN38_PYPTO_PORT.md#推理开销对照
[short512]: validation/pypto-qwen38/optimization-20261128/short512.json
[short1024]: validation/pypto-qwen38/optimization-20261128/short1024.json
[rows259]: validation/pypto-qwen38/online-datasets-20261119/rows257/npu259/report.json
[linear262]: validation/pypto-qwen38/online-datasets-20261119/rows257/training-linear-v262/report.json
[rows263]: validation/pypto-qwen38/online-datasets-20261119/rows257/training-rows-v263/report.json
[compact]: QWEN38_PYPTO_ROW_LAYOUT.md
[verify28]: validation/pypto-qwen38/optimization-20261128/serving-verify-decisions.json
[gnr]: validation/pypto-qwen38/kernel-optimization-20261109/gdn-refactor-values64.json
[gni]: validation/pypto-qwen38/kernel-optimization-20261109/gdn-inlinenorm.json
[gnv]: validation/pypto-qwen38/kernel-optimization-20261109/gdn-vreshape.json
[gno]: validation/pypto-qwen38/kernel-optimization-20261109/gdn-output-only.json
[gnaux]: validation/pypto-qwen38/kernel-optimization-20261109/gdn-aux-release.json
[short16]: validation/pypto-qwen38/optimization-20261128/short512-block16.json
[proj16]: validation/pypto-qwen38/optimization-20261128/single-projection.json
[vp16]: validation/pypto-qwen38/optimization-20261128/verify-packet-16.json
[compact16]: validation/pypto-qwen38/optimization-20261128/serving-compact-single.json
[tile29-16]: validation/pypto-qwen38/optimization-20261129/tile16.json
[tile29-32]: validation/pypto-qwen38/optimization-20261129/tile32.json
[restore29]: validation/pypto-qwen38/optimization-20261129/restore.json
[conv29]: validation/pypto-qwen38/optimization-20261129/snapshot-conv.json
[snap29]: validation/pypto-qwen38/optimization-20261129/serving-prefix-snapshots.json
[restore-tiles29]: validation/pypto-qwen38/optimization-20261129/restore-tiles.json
[serving-restore29]: validation/pypto-qwen38/optimization-20261129/serving-parallel-restore.json
[serving-restore-t129]: validation/pypto-qwen38/optimization-20261129/serving-parallel-restore-temperature1.json
[mtp29]: validation/pypto-qwen38/mtp-comparison-20261129/README.md
