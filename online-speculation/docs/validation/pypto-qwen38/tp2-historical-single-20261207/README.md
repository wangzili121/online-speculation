# 单请求历史配置复测

在 61 的同一对 A2 卡 6/7 上，使用 TP2 与 BF16 27B，按原先的 24 条输入逐条运行。输入为 511–896 token，每条生成 64 token，prefill 分块上限 256，总上下文和全局预算均为 1024。关闭 prefix cache 和异步调度。原生基线来自 `3e5d21ce`，Orthrus 使用部署版 `1ccbd422`。所有结果均逐 token 匹配同轮 AR。

| 路径 | 吞吐 tok/s | 平均接受数 | TTFT p50 ms | TPOT p50 ms |
| --- | ---: | ---: | ---: | ---: |
| AR | 19.48 |  | 476.91 | 44.74 |
| 原生 MTP3 | 51.76 |  | 493.62 | 12.15 |
| Orthrus K8、六候选受控回放 | 51.48 | 4.793 | 403.28 | 13.67 |
| Orthrus K8、七候选真实 head | 35.14 | 2.485 | 402.90 | 22.20 |

六候选回放完整计入真实 draft 调用，再注入可控接受长度。累计 261 个验证轮次、接受 1,251 个候选。相同接受数的历史测点为 51.84 对 51.51 tok/s，领先 0.64%。这次落后 0.54%，整组差 0.161 秒。两组实测支持在这批请求上约 4.8 个接受数处接近打平。真实 head 的测点与回放独立，结果低于原生 MTP3。[历史对照](https://github.com/wangzili121/online-speculation/blob/a40c979/online-speculation/docs/validation/pypto-qwen38/tp2-round7-20261205/single-4793-native-prefill-ab.json)
