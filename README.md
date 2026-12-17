# Wave 5-C LongSWE Draft 选页质量门控

这套参考脚本使用同一 Qwen3.8-27B BF16 原生 vLLM AR teacher、同一冻结 Orthrus K16 head。对每个实际出字 anchor，读取该请求的已提交历史，分别计算全历史 Draft、静态 8K（4 sink + 60 local）、动态 64/96 页的 min/max 与 mean 打分 Draft。每层使用该臂自己的真实 Q，保持原始位置编码与全部当前 Draft 局部 K/V。另设 full-repeat 重复全历史臂衡量数值本底波动，GDN 采用显式 FP32 递推。按随后真实 AR greedy token 序列计算连续接受前缀。参考脚本不改 Target 参数、缓存或调度，不测产品核性能。

参考代码适用于同步 eager 的 vLLM-Ascend TP4 V1 worker（白区固定环境 vLLM 0.32.0），使用原生 Qwen3.5/3.8 hybrid KV/GDN cache。应先按黄区的四卡分配、锁及空闲检查规程取得设备。请使用与黄区已有 Qwen3.8 vLLM 服务一致的运行时和模型，head 为当时传给 `--orthrus-head` 的冻结 native safetensors 目录（含 manifest.json）。若 head 仍是 TP2，以下转换只做等值切片。黄区已知转换产物是 TP2 K32 训练 head（step 750），通过 `--physical-block-size 16` 生成独立 TP4 K16 推理 manifest，并保存原始 `source-manifest.json`；不会重训或修改原始权重。

```bash
cd wave5-longswe-gate
MODEL=/path/to/Qwen3.8-27B
HEAD=/path/to/frozen-yellow-orthrus-head
# 若现有 manifest.json 显示 tp_size=4，直接跳过这一步。
python3 prepare_head.py --model "$MODEL" --head "$HEAD" --output "$PWD/head-tp4" --physical-block-size 16
# 仅当上一步完成了 TP2→TP4 切片时，设置 HEAD="$PWD/head-tp4"。
```

快速门控，每档 2 条真实 LongSWE 任务、160 个实际输出 token、每 8 token 取一个共同 anchor。通过快速门控或接近 3% 临界值时，进一步用每 token anchor（`--anchor-stride 1`）和更多样本复核。后一模式可从真实 teacher 轨迹重建各 arm 的自然连续接受轮次。

```bash
VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTHONPATH="$PWD:$PWD/src:${PYTHONPATH:-}" \
  python3 gate_main.py \
  --model "$MODEL" --head-dir "$HEAD" --tp 4 \
  --mask-token-id 1 --block-size 16 --max-model-len 140000 \
  --kv-cache-memory-bytes 12884901888 --gpu-memory-utilization 0.88 \
  --fixture "$PWD/long-prompts.json" --gate-output "$PWD/gate-yellow-quick" \
  --samples-per-length 2 --output-tokens 160 --anchor-stride 8
python3 score_gate.py gate-yellow-quick/c-gate.json
```

更严格的自然接受数复核可使用新输出目录 `gate-yellow-natural`，将最后的参数改为 `--samples-per-length 2 --output-tokens 96 --anchor-stride 8 --natural-rollout`。该模式保留全历史、全历史重复、静态 8K、Mean 64/96 页五臂，在实际自然轮次需要候选时才计算，同时保留每 8 token 的共同 anchor；以真实 AR 序列回查每个完成的轮次。若希望同时保留所有七臂并在每 token 位置取候选，可用 `--samples-per-length 4 --output-tokens 128 --anchor-stride 1`。必须使用新目录，防止候选带混入上一轮结果。请保存 `c-gate.json`、`c-tape.jsonl`、`c-identity.json`、`c-warm-controls.json`，并保留完整日志。短输入首次执行记录原生 AR 重复轨迹，并在所有 worker 对比参考计算前后的实际 Target KV/conv/GDN 与采样结果。每条长输入首次 anchor 同样检查。若原生 AR 重跑有差异，质量门控在每条请求实际生成的同一轨迹上对六臂进行配对，不能把离线门控当作生产 Target 精度证明。若使用其他模型 mask token ID，以冻结 manifest 中的值为准。

`long-fixture.json` 记录实际 LongSWE 条目 ID、Qwen token 长度及哈希。输入源固定为 Steefano/LCB revision `989d5eff750d65a72c522e47f8f745ef2e22906b`、`LongSWE_Bench.zip` SHA256 `2bb12e878e6b15f3acb716ac380f3af46c275514164b115bc82c46b77408aad7`。实际文本未截断。门控以相同真实上下文和 anchor 的接受数变化为主，动态策略在 64K 和 128K 均相对 full / full-repeat 损失 ≤3% 且显著优于 static，同时全历史重复波动不超过 3%，才进入设备核开发。

## 黄区直接启动

已向黄区评测对话核对过配置。默认使用模型 `/workspace/models/wangzili/Qwen3.8-27B`、既有 TP2 K32 训练 step750 转换产物 `/workspace/models/wangzili/orthrus-eval-work/tp4-deepspec/heads/0b1f6e7db97cd743f15dccda9d85f70042f7146505ea32403aa83363940ae3fd` 及本地已有镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1`。遵循黄区既有四卡锁与空闲检查，设置自己已获得的四张物理卡号，随后从包目录执行：

```bash
# NPU_DEVICES 使用已经锁定的物理卡号，例如 0,1,2,3
NPU_DEVICES=0,1,2,3 \
RESULT=/workspace/models/wangzili/orthrus-eval-work/wave5-gate-$(date +%Y%m%d-%H%M%S) \
bash yellow_run.sh
```

`yellow_run.sh` 沿用黄区现有镜像启动、驱动挂载、HCCL 网卡定位，并将容器工作目录设为可写的 `/results`（黄区 rc1 会创建 `runtime/report`）。独立产生新目录中的四份 K16 物理分片和 96-token 自然门控结果。若第一次运行已转换 `head-tp4-k16/manifest.json`，可通过 `HEAD=/第一次结果目录/head-tp4-k16` 复用已转换权重，并为 RESULT 指定新目录。脚本和真实公开 LongSWE 输入已在白区 vLLM 0.32 V1 参考运行时实测；黄区 rc1 和冻结高接受 head 尚待实际复跑。若黄区 runtime 接口存在差异，保留 `run.log` 和异常回执。
