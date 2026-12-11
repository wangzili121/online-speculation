#!/usr/bin/env bash
set -euo pipefail
umask 077

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WORK_ROOT="${WORK_ROOT:-/workspace/models/wangzili/orthrus-eval-work}"
export MODEL_ROOT="${MODEL_ROOT:-/workspace/models/wangzili/Qwen3.8-27B}"
export NPU_DEVICES="${NPU_DEVICES:-4,5}"
export ARMS='base ffn-middle4 gdn-middle3 full-middle1'
unset HEAD_ROOT EVAL_IMAGE

# Reference used by ubtree's nine-dataset k16-one-pass run.
reference="$(python3 - "$WORK_ROOT/results" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

expected = "dbc72e5f182075d33ae82cfad8c11c69341fded5802475d7798f89ff3f6cdea6"
root = Path(sys.argv[1])
for report in sorted(root.glob("*/k16/report.json")):
    if (report.parent / "workload.json").is_file() and sha256(report.read_bytes()).hexdigest() == expected:
        print(report.parent)
        break
else:
    raise SystemExit(f"Missing the original nine-dataset K16 report (SHA-256 {expected}) under {root}")
PY
)"

output="$(mktemp -d "$WORK_ROOT/results/k16-sublayers-yellow-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
printf 'Reference: %s\nResults: %s\n' "$reference" "$output"

RUN_DIR="$output/smoke" bash "$here/run.sh" "$here/.." "$reference" \
  --one-pass --datasets gsm8k alpaca --per-dataset 1 --cap 64
RUN_DIR="$output/screen" bash "$here/run.sh" "$here/.." "$reference" \
  --one-pass --datasets alpaca livecodebench gsm8k --per-dataset 4
