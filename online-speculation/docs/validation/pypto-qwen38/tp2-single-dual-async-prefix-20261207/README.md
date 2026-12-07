# Qwen3.8-27B TP2 单、双请求异步与前缀缓存验收

候选版本为 `ffa39f9`。固定 head、K8、7 个候选、双 A2，服务容量为 2，按客户端并发 1 和 2 各跑一轮。总上下文为 1024，prefill 每步最多 127 token，token budget 为 1024。采用实际 HTTP/SSE，基线为 `3e5d21c` 的 target-only 运行，另应用 Python 3.10 下捕获 `asyncio.TimeoutError` 的 SSE 兼容修复。基模、AR 执行与算子保持该上游版本。

CPU 回归 41 项通过。`probe_scheduler_cpu.py` 用真实调度器和可控的 verifier 输出，确认开关前后单、双请求的 token 顺序，并观察到异步预排。真实 27B tokenizer 检查了 12 条请求，包含 128、256 和 512 的 KV 页边界。

实机同时开启异步和 prefix cache。单、双请求各跑 12 条 greedy 请求，各产生 427 个 token，全部逐 token 对齐串行 AR。采样在 `temperature=1, top_k=8` 下各跑 6 条请求，两种并发都实际发出了候选。调度记录有 338 次预排；双请求的 132 个请求验证轮次共调用 74 次 verifier。

共享前缀用例先预热 254 个 token，再发出两条不同后缀。单、双请求均命中两次，生成结果都和 AR 一致。HTTP/SSE 第一个 token 后断开触发了取消，腾出的槽位可以继续使用。Chat completion 的 greedy 输出也对齐了 AR。实验结束后 4、5 卡均已释放。

本轮负载用于功能验收。异步和 prefix cache 的单独性能贡献仍需同条件的开关对照。
