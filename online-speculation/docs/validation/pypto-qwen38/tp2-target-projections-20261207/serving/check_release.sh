#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
experiment=$(cat experiment.pid)
until test -f experiment.exit; do
    kill -0 "$experiment" || exit 76
    sleep 5
done
test "$(cat experiment.exit)" = 0
base=/data/disk1/wangzili
model=/data/disk/wangzili/orthrus-qwen38-eval-model-1d4bf0f
head="$base/qwen38-historical-head-retest-20261202/head"
export ORTHRUS_COMPACT_VERIFY_CAPACITY=32
(
    cd ../target-aligned-pair-native
    COMPARE_MODES=ar,mtp3 python3 -u launch_phase_profile.py 6 7 "$model" "$head"
)
tar xf release-source.tar
COMPARE_MODES=orthrus python3 -u launch_probe.py 6 7 "$model" "$head"
