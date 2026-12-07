# Prefill 分块与错峰补位对照

各表按自己的卡对、模型、请求流和批量配置对比。贪心输出均以同配置串行 AR 为参考。回放在真实 draft 和验证计算之外控制接受前缀，真实 head 的数据单列。

## 8 并发，128-token prefill 分块

167 的 A2 2、3 卡。24 条 511–896 token 的输入，每条输出 64 token。每步预算 1024，Orthrus 为 `f28b1de`，原生基线为 `adeaeb1`。以下四组均与串行 AR 对齐。

| 路径 | tok/s | 平均接受 |
| --- | ---: | ---: |
| 滚动 AR | 59.27 | |
| 原生 MTP3 | 128.37 | |
| Orthrus 真实 head | 89.58 | 2.462 |
| Orthrus 近 4.8 回放 | 120.32 | 4.879 |
| Orthrus 高接受回放 | 130.95 | 6.379 |

由这两个回放点做线性插值，打平约在 6.02 个接受 token。6.379 是实测过线点。较早 61 卡对曾在 4.724 时过线，本次发布版在另一卡对未复现该结果。

[原生 MTP3](prefill128/mtp3-prefill128.json) · [Orthrus](prefill128/orthrus-prefill128.json)

## 8 并发，512-token prefill 分块

同一对 A2、同 24 条请求，将每步预算改为 2048。滚动原生 AR 和原生 MTP3 分别在请求 12 的输出索引 1、请求 6 的输出索引 19 首次与串行 AR 分叉。Orthrus 真实 head 和近 4.8 回放均逐 token 对齐，分别为 97.68 和 130.31 tok/s。回放平均接受 4.888。该配置的吞吐对照缺少输出正确的原生 MTP3 结果。

[原生 AR](prefill512/ar-prefill512.json) · [原生 MTP3](prefill512/mtp3-prefill512.json) · [Orthrus](prefill512/orthrus-prefill512.json)

## 32 并发，错峰补位

61 的 A2 6、7 卡。64 条输入为 251–509 token，输出限制为 33–123 token，总输出 4744 token。每请求 prefill 分块为 32，预算为 1024，逐 token 校验全部通过。

| 路径 | tok/s | 平均接受 |
| --- | ---: | ---: |
| 滚动 AR | 125.43 | |
| 原生 MTP3 | 204.48 | |
| Orthrus 真实 head | 129.72 | 2.457 |
| Orthrus 近 4.8 回放 | 165.59 | 4.853 |

近 4.8 距 MTP3 约 19%，约需从整流 28.65 秒中再省 5.45 秒。该组 38 次普通混合调用的设备时间合计 11.28 秒，另有 4.00 秒纯 prefill、6.61 秒验证和 5.63 秒起草。部分批融合命中 17、18、23 个活跃请求的三次验证。该负载用于解释动态批次下的成本，尚无过线测点。

[原生 AR](staggered/ar-staggered.json) · [原生 MTP3](staggered/mtp3-staggered.json) · [Orthrus](staggered/orthrus-staggered.json)
