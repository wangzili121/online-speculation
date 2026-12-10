# Qwen3.8-27B 离线 head 缩层对照

先测训练好的全层 head 在同卡 MTP3 基线下的表现，再看跳层省下的时间是否抵得过接受数的下降。三档 Orthrus 使用同一份训练好的权重和相同的 K8 设置，每轮最多提出七个候选。48 层保留前 24 和后 24 层，32 层保留前 16 和后 16 层。每四层的 GDN 与 Full Attention 组合按原顺序执行，KV 和 GDN 历史沿用原层号。这一步直接跳层，给后续 AttnRes 续训提供起点。

各组固定 TP2、单请求 greedy、同一基模和同一对 A2。正式阶段使用 DeepSpec GSM8K 原始顺序的前 32 题，开启 thinking，按 EOS 停止，上限 4,096 个输出 token。短测使用前两题，上限 64。每组有一条独立预热请求。某一档 Orthrus 若与 MTP3 分叉，脚本会停掉该档并保留对应的逐请求报告，其余档位继续运行。

## 执行

首次从私仓 HTTPS 克隆本分支。使用已经配置的 GitHub PAT。模型和训练权重保持在现有目录。

```bash
cd /home/wangzili/qwen38-orthrus-after-training
GIT_TERMINAL_PROMPT=0 git -c http.version=HTTP/1.1 clone \
  --depth 1 --single-branch --branch feature/qwen38-company-depth-eval \
  https://github.com/wangzili121/online-speculation.git company-depth-eval
cd company-depth-eval/online-speculation/deploy/company-eval/depth-study

export MODEL_ROOT=/workspace/models/wangzili/Qwen3.8-27B
export HEAD_PT=/workspace/models/wangzili/best_tpf_draft
export NPU_DEVICES=4,5

bash run.sh smoke
bash run.sh gsm8k
```

把 `NPU_DEVICES` 改成实际分配的两张卡。默认复用已安装的 `orthrus-qwen38-runtime:cann911-9875278` 镜像，以及现有 `orthrus-eval-work/data/deepspec-gsm8k.jsonl`。数据缺失时在宿主机通过 HTTPS 取固定版本并验哈希。首次使用这套运行环境时，在本目录执行 `bash ../runtime.sh` 构建镜像。两套 serving 源码随分支固定，见 `sources/SHA256SUMS`，运行阶段无需拉取模型仓。MTP3 固定于 `3e5d21c`，Orthrus 固定于已用于缩层实验的 `004e377`。可用 `RUNTIME_IMAGE` 指定兼容的已有镜像。

脚本先核对 18 个 BF16 分片和模型元数据。兼容 ModelScope 下载的权重，模型目录只读挂载。四个 Goal Plus rank 会转换成两份 TP2 shard，转换结果可复用。若已有经公司脚本转换且带 `conversion.json` 的 TP2 head，可直接指定 `HEAD_ROOT`。

## 结果

每次生成独立结果目录，终端打印 `Results`。每组状态记录在 `status.csv`。完整跑通后，发回 `comparison.csv` 即可。其中包含端到端吞吐、每轮接受数、起草及验证墙钟耗时、验证调用比例、以及按当前耗时估算的追平 MTP3 所需接受数。若某组失败，可同时发回该组的 `*.log` 末尾和对应的 `*.json`。这些文件均不包含权重。

完整运行按 MTP3、Orthrus 64 层、48 层、32 层顺序执行。四组共享相同验收口径。K16 和现有正式服务的成绩使用各自的报告。
