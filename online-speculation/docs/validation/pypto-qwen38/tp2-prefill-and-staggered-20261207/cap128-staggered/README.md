# 32 并发错峰回填，128-token prefill 分块

固定 64 条请求、251–509 输入 token、33–123 输出 token，全部输出共 4744 token。167 的同两张 A2，TP2，1024 总上下文和 1024 单步预算，32 个活跃请求连续补位。使用 `f28b1de` 的 Orthrus K8，单次 verifier 最多处理八个请求。原生路径为已对齐的 `adeaeb1`。

| 模式 | 吞吐 | 平均接受数 | 与串行 AR 一致 |
| --- | ---: | ---: | --- |
| 原生 MTP3 | 289.38 tok/s | | 4744 token 全部一致 |
| Orthrus 真实 head | 132.68 tok/s | 2.470 | 4744 token 全部一致 |
| Orthrus 近 4.8 回放 | 180.12 tok/s | 4.876 | 4744 token 全部一致 |
| Orthrus 高接受回放 | 203.49 tok/s | 6.304 | 4744 token 全部一致 |

原生滚动 AR 在第 28 个请求分叉，相关吞吐留在原始结果里用于分析。表里的每组输出均和同一分块配置的串行 AR 对照。当前测点未超过同卡 MTP3。近 4.8 的回放中有 29 次普通混合调用和 123 次验证，设备调用累计分别约 10.22 秒和 7.28 秒，起草墙钟约 6.86 秒。

[串行与滚动 AR](ar-staggered.json) · [MTP3](mtp3-staggered.json) · [Orthrus](orthrus-staggered.json) · [测试入口](probe_aligned.py)
