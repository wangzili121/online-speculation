#!/usr/bin/env bash
# Source in compiler/runtime processes, keeping venv packages ahead of CANN Python.
if [[ -r /usr/local/Ascend/cann-9.1.1/set_env.sh ]]; then
    source /usr/local/Ascend/cann-9.1.1/set_env.sh
elif [[ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    echo 'CANN set_env.sh missing' >&2
    return 1
fi
export PATH="/opt/orthrus-runtime/bin:$PATH"
export PYTHONPATH="/opt/orthrus-runtime/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset PTOAS_ROOT PYPTO_SKIP_RUNTIME_PIN_CHECK
