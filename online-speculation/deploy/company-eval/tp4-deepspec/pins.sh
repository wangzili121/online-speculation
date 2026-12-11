#!/usr/bin/env bash
BENCH_STATE=${BENCH_STATE:-/workspace/models/wangzili/orthrus-eval-work/tp4-deepspec}
PYPTO_REPO=${PYPTO_REPO:-$BENCH_STATE/serving}
PYPTO_URL=${PYPTO_URL:-https://github.com/wangzili121/Qwen3.8-27B.git}
PYPTO_REV=${PYPTO_REV:-66f4f26a513da55d0f72be1b21b12df36a0ec47a}
PYPTO_SUBDIR=pypto-serving-qwen3.8-27B-tp4
PYPTO_CORE_PIN=98752784548b777b2377a9084411c3716eb341d6
SIMPLER_PIN=c1f89ea431f5306f78c0e4ab9573c829756d7f1e
PTOAS_VERSION=0.65
VLLM_IMAGE=${VLLM_IMAGE:-quay.io/ascend/vllm-ascend@sha256:f040ca190fe5c5864a5491b2cbe19e687966ae8609b8a68fccc2c1ad1d260cbe}
