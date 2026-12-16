#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set a dedicated result directory}"
: "${1:?Provide the W8 stage directory that contains summary.csv}"
export CORE_MTP_BASELINE
CORE_MTP_BASELINE=$(cd -- "$1" && pwd -P)
export CORE_FIXTURE="$CORE_MTP_BASELINE/fixture.json"
suite=${2:-longswe}
case "$suite" in
    longswe) export NPU_DEVICES=4,5,6,7 ;;
    speed) export NPU_DEVICES=0,1,2,3 ;;
    *) echo "Usage: bash run-long-w16.sh W8_STAGE [longswe|speed]" >&2; exit 2 ;;
esac
export CONCURRENCY=1,4,8 TP4_PARALLEL=1 LONG_VERIFY_WIDTH=16
export PYPTO_ORTHRUS_CACHE_TASK_ARGS=1
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$("${BENCH_PYTHON:-python3}" - "$BENCH_STATE/heads" "$CORE_MTP_BASELINE" "$suite" <<'PY'
import json
from pathlib import Path
import sys

cache, old = map(Path, sys.argv[1:3])
if json.loads((old / "fixture.json").read_bytes())["suite"] != sys.argv[3]:
    raise SystemExit("The selected W8 stage is for a different suite.")
receipt = (old / "head-conversion.json").read_bytes()
matches = sorted(p.parent for p in cache.glob("*/conversion.json")
                 if not p.parent.name.startswith(".") and p.read_bytes() == receipt)
if not matches:
    raise SystemExit("The original W8 head is missing from the local conversion cache.")
print(matches[0])
PY
)
exec bash run-core.sh full "$suite"
