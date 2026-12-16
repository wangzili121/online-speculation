#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./pins.sh
: "${RUN_DIR:?Set a dedicated result directory}"
: "${1:?Provide the W8 stage directory that contains summary.csv}"
export CORE_MTP_BASELINE
CORE_MTP_BASELINE=$(cd -- "$1" && pwd -P)
export CORE_FIXTURE="$CORE_MTP_BASELINE/fixture.json"
export CONCURRENCY=1,4,8 NPU_DEVICES=4,5,6,7 TP4_PARALLEL=1 LONG_VERIFY_WIDTH=16
export PYPTO_ORTHRUS_CACHE_TASK_ARGS=1
export CORE_FROZEN_HEAD
CORE_FROZEN_HEAD=$("${BENCH_PYTHON:-python3}" - "$BENCH_STATE/heads" "$CORE_MTP_BASELINE" <<'PY'
from pathlib import Path
import sys

cache, old = map(Path, sys.argv[1:])
receipt = (old / "head-conversion.json").read_bytes()
matches = sorted(p.parent for p in cache.glob("*/conversion.json")
                 if not p.parent.name.startswith(".") and p.read_bytes() == receipt)
if not matches:
    raise SystemExit("The original W8 head is missing from the local conversion cache.")
print(matches[0])
PY
)
exec bash run-core.sh full longswe
