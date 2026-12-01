#!/usr/bin/env bash
set -e
source /opt/runtime-env.sh
export PYTHONPATH="/opt/orthrus/qwen:/opt/orthrus/learner/src${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    convert) shift; exec python /opt/orthrus/convert_head.py "$@" ;;
    *) exec python /opt/orthrus/benchmark.py "$@" ;;
esac
