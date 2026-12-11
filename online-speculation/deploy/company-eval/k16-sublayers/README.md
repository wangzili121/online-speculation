# Orthrus K16 · 冻结权重子层消融

复用一轮已完成的黄区 K16 评测的镜像、TP2 head、tokenized 请求和 greedy AR 输出。每组都重新跑请求。实验通过挂载在容器中替换两个 draft 内核源文件，复用本地已有镜像。Target 验证、正式 KV/GDN 状态、块宽和预训练权重沿用原路径。脚本适配 `cf702309` 的 PyPTO 起草图，遇到不匹配的源码锚点会在占卡前退出。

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

梁博九数据集一次验完 K16 的原始评测可以用 `bash run-yellow-zone.sh` 直接定位。它按同一份参考报告的 SHA-256 找出结果目录，沿用其镜像和 TP2 head，为四组开启一次验证 K16。默认使用原来的 4、5 卡，短测通过后自动开始正式筛选。终端打印的结果目录下有 `smoke` 和 `screen` 两个子目录。

## 手动指定其他 K16 评测

从本实验分支进入 `k16-sublayers` 目录。将 `K16_RUN` 指到梁博最新权重对应的已完成 **全层、TP2、并发 1、greedy K16** 结果目录。目录需要包含 `report.json` 和 `workload.json`，报告需要包含 `phases.ar_stream`。脚本从报告定位镜像，并在 `$WORK_ROOT/heads` 下按 SHA-256 查找同一次运行的转换后 head。若 head 另存，设置 `HEAD_ROOT` 指向含 `manifest.json` 和两份分片的目录。

```bash
git clone --depth 1 --single-branch --branch codex/qwen38-k16-sublayer-ablation \
  https://github.com/wangzili121/online-speculation.git orthrus-k16-ablation
cd orthrus-k16-ablation/online-speculation/deploy/company-eval/k16-sublayers
export K16_RUN=/path/to/latest-eval/k16
export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export WORK_ROOT=/workspace/models/wangzili/orthrus-eval-work
export NPU_DEVICES=4,5   # 换成已分配的卡号
npu-smi info

# 先验证四套设备图。每个数据集 1 条请求，每条最多 64 个输出 token。
export ARMS='base ffn-middle4 gdn-middle3 full-middle1'
bash run.sh .. "$K16_RUN" \
  --datasets gsm8k alpaca --per-dataset 1 --cap 64

# 第一轮筛选。每个数据集 4 条请求，沿用原评测输出上限。
bash run.sh .. "$K16_RUN" \
  --datasets alpaca livecodebench gsm8k --per-dataset 4
```

短测确认每组可以编译、输出一致、有真实起草轮次。第一轮每个数据集选取覆盖参考输出长度范围的四条请求。默认复用原报告的 verifier 策略。原镜像 ID 在当前机器不可用时，可用 `EVAL_IMAGE` 指向本机已有的同版本镜像。宿主机沿用手动设备映射时设置 `NPU_MODE=manual`。

如果模型目录是包含宿主机绝对路径软链接的视图，将 `MODEL_ASSETS` 设为这些链接指向的模型根目录。该目录会以原路径只读挂入容器。

终端打印结果路径。回传 `comparison.csv`、`status.csv` 即可，失败组补该组 `run.log` 末尾。汇总只使用完整且与 AR token 一致的组。先看包含 prefill 的 `e2e_tok_s` 和 `e2e_vs_base_pct`，再用 `decode_ms_per_token` 判断省下的整轮时间是否抵掉每轮有效提交数的降幅。这个字段只计算 decode，剔除 prefill 产出的首 token。

筛出稳定更快的一组后，将 `ARMS` 设为 `base` 加该组，用 `--per-dataset 0` 对请求全量复测。下一轮若 FFN 胜出，可比较 `ffn-early4`、`ffn-middle4` 和 `ffn-late4`。`layer-middle4` 可作为更激进的对照单独测。
