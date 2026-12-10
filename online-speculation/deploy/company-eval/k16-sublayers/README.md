# Orthrus K16 · 冻结权重子层消融

复用一轮已完成的黄区 K16 评测的镜像、TP2 head、tokenized 请求和 greedy AR 输出。每组都重新跑请求。只替换容器内的两个 draft 内核源文件，改动保存在本次结果目录。Target 验证、正式 KV/GDN 状态、块宽和预训练权重沿用原路径。脚本适配 `cf702309` 的 PyPTO 起草图，遇到不匹配的源码锚点会在占卡前退出。

| 组 | 跳过的 draft 计算（原模型 0-based 层号） |
| --- | --- |
| `base` | 原版 K16 |
| `ffn-middle4` | 28–31 层 FFN |
| `gdn-middle3` | 28–30 层 GDN mixer |
| `full-middle1` | 31 层 Full Attention mixer |
| `layer-middle4` | 28–31 层 mixer 和 FFN |
| `ffn-early4`、`ffn-late4` | 可选，分别跳过 4–7、48–51 层 FFN |

每次跳过都从起草设备图中省去对应投影和 TP 归约，残差直接传递。TP 的 epoch 只数实际执行的归约。第一轮消融是对这四层的局部敏感度探测，每个结果对应一个受测配置。

## 黄区执行

从本实验分支进入 `k16-sublayers` 目录。设置 `K16_RUN` 为最新 **已完成 K16** 结果目录（含 `report.json`、`workload.json`，报告含 `ar_stream`）。设置 `HEAD_ROOT` 为该次运行的 **转换后 TP2 head**。若保存在原工作目录的 `heads` 缓存，可省略，由报告中的 SHA-256 自动选取。

```bash
git clone --depth 1 --single-branch --branch codex/qwen38-k16-sublayer-ablation \
  https://github.com/wangzili121/online-speculation.git orthrus-k16-ablation
cd orthrus-k16-ablation/online-speculation/deploy/company-eval/k16-sublayers
export K16_RUN=/path/to/latest-eval/k16
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export HEAD_ROOT=/path/to/converted/tp2/head
export NPU_DEVICES=4,5   # 换成已分配的卡号

ARMS='base ffn-middle4' bash run.sh .. "$K16_RUN" \
  --datasets gsm8k alpaca --per-dataset 1 --cap 64

bash run.sh .. "$K16_RUN" \
  --datasets gsm8k alpaca livecodebench --per-dataset 4
```

第一条用两条短请求确认每组可以编译、输出一致、有真实起草轮次。第二条默认沿用原报告输出上限，取四条覆盖输出长度范围的已保存请求。测全部请求用 `--per-dataset 0`，在 `--datasets` 中列出所需数据集。默认复用原报告的 verifier 策略，可以用 `--one-pass` 给所有组固定同一个单次 K16 verifier。仅在原镜像没有保留时用 `EVAL_IMAGE` 显式指定同版本镜像。宿主机没有安装 Ascend Docker Runtime 时可沿用已有的 `NPU_MODE=manual` 配置。

如果模型目录是包含宿主机绝对路径软链接的视图，将 `MODEL_ASSETS` 设为这些链接指向的模型根目录。该目录会以原路径只读挂入容器。

终端打印结果路径。回传 `comparison.csv`、`status.csv` 即可，失败组补该组 `run.log` 末尾。汇总只使用完整且与 AR token 一致的组。表中有包含 prefill 的端到端吞吐、解码整轮时间、起草和验证时间、每轮接受与提交数，以及相对本次同卡原版 K16 的变化。

建议先比较中间四层的四种裁剪。以相同请求的完整吞吐排序，检查省下的整轮时间是否抵掉有效提交数的降幅。四题筛选中的最好项，再扩大到其余弱项和数学强项。
