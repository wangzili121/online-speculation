# K16 TP2 单请求、多请求和上下文优化

固定 Qwen3.8-27B BF16、双 A2 TP2、单服务 P/D 同池、greedy、固定 head、关闭前缀缓存。
基线模型分支为 cf702309e9826679bf89e4c6a8bb3354e10c9182。
按 Serving Blueprint d7bb51fb2843921db2b48702cfaa9ce08bfc1dfe 的固定长度和分层 trace
工作流执行。参考 Infra Playground 的 PyPTO Kernel Optimization skill。服务使用固定输出
64 token 的本地 HTTP SSE，对照臂共用常驻模型。原始计时和诊断 trace 分开采集。
同组请求使用相同 token 序列、卡对、模型和 head。两台机器的 head 不同。
61 使用全层历史训练 head，111 使用 step160 四层后缀 head。

- 量出 4 行与 8 行 verifier 的完整服务耗时和验证调用数，覆盖低接受率及受控高接受率。
- 用四请求 M64 draft 形状增加 K16 并发。对照 AR，比较 greedy 输出和验收路径。
- 将 8K 的起草 Attention 直写到各请求输出切片，保留历史分段与合并顺序。
- 在真实 LM head 上检查 M64 的完整词表投影及 Top-1 融合。使用掩码行、并列 logits、
  NaN、无穷和值比较，避免混用 target verifier 和 draft 投影的归约规则。
- 将 128-token prefill cap 与 256 cap 对照，分别检查同 cap 的 AR 和 Orthrus、
  以及 AR 跨 cap 输出。跨 cap 有输出差异时保留基线口径。
