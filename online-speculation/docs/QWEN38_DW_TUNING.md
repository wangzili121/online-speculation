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
