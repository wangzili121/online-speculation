# Qwen3.8-27B TP2 单请求 K16 验证策略

固定 head、单请求、greedy 的 16 行 verifier 模式可以设置
`ORTHRUS_K16_VERIFY_POLICY=one_pass`，一次提交 anchor 和本轮最多 15 个候选。
默认 `adaptive` 按前缀长度升档。请求尾部仍按有效行数选 4、8 或 16 行 kernel。K32 继续使用按前缀升档。temperature>0 继续使用按需
抽样和原 verifier 切分。

[部署提交](https://github.com/wangzili121/Qwen3.8-27B/commit/4c224615ce6dfb2d4d45db2854ed237b35909f73)

## 测量设置

167 的 0／1 卡，同一个 27B TP2 worker、固定 head，最大总上下文 4096，单次
prefill 分块 256 token，预算 1024 token。DeepSpec MBPP、HumanEval 各两条，
每条固定输出 96 token，两个策略按题交错顺序。另用短输入与 3400-token 输入
做受控回放，每轮分别提供 0／10 个正确候选后插入一个错误候选。回放实际运行
draft 和验证，计时用于比较验证策略成本。temperature=1 对照比较同种子的
输出和每种验证宽度调用次数。

脚本 `launch.py` 依赖 [单请求矩阵](../tp2-k16-solo-20261209/reproduce/)
中的 `benchmark.py`、`width_sources.py`、`launch_probe.py` 及节点现有
PyPTO host runtime。启动时从目录加载同一份部署代码，运行
`BENCH_CONTEXT=4096 python3 -u launch.py 167`。

## 实测结果

| 场景 | 平均接受候选 | 验证调用数 adaptive → one_pass | 吞吐 adaptive → one_pass tok/s |
| --- | ---: | ---: | ---: |
| MBPP | 1.78 | 68 → 68 | 32.99 → 31.82 |
| HumanEval | 2.58 | 53 → 53 | 40.88 → 39.51 |
| 短／长输入，首候选拒绝回放 | 0 | 70 → 70 | 9.39 → 9.11 |
| 短／长输入，最多接受 10 候选回放 | 8.00 | 10 → 8 | 27.42 → 28.25 |

16 条 Orthrus greedy 对照与 AR 逐 token 一致。两组 temperature=1 同种子采样
的输出和验证形状一致。43 项 CPU 回归通过。低接受数的代码题没有省下验证调用，
所以当前以 adaptive 为通用默认，one_pass 作为高接受场景的配置选项。

[CPU 回归](cpu-tests.txt) · [实机原始数据](report.json)
