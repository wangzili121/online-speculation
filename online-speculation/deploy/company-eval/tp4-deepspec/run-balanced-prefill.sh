#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CORE_BALANCED_RETAKE=1
: "${PRIOR_PREFILL_RUN:?Set the 63493da campaign to wait for}"
exec bash run-prefill-retake.sh "$@"
