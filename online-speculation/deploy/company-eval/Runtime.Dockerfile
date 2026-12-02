ARG CANN_IMAGE
FROM ${CANN_IMAGE}
SHELL ["/bin/bash","-o","pipefail","-c"]
USER root
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/orthrus-runtime/bin:$PATH \
    PYTHONNOUSERSITE=1 \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN command -v git && command -v g++ && command -v make || \
    (apt-get update && apt-get install -y --no-install-recommends git g++ make && rm -rf /var/lib/apt/lists/*)
RUN python3.10 -m venv /opt/orthrus-runtime || \
    (apt-get update && apt-get install -y --no-install-recommends python3.10-venv && \
     python3.10 -m venv /opt/orthrus-runtime && rm -rf /var/lib/apt/lists/*)
COPY pypto /opt/pypto-src
COPY ptoas-*.whl /tmp/ptoas/
COPY runtime-env.sh /opt/runtime-env.sh
COPY runtime-requirements.txt /opt/runtime-requirements.txt
ARG BUILD_JOBS=6
ARG BUILD_PIP_INDEX_URL
ARG BUILD_PIP_TIMEOUT=30
ARG BUILD_PIP_RETRIES=2
RUN source /opt/runtime-env.sh && \
    export CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_JOBS" && \
    export PIP_TIMEOUT="$BUILD_PIP_TIMEOUT" PIP_RETRIES="$BUILD_PIP_RETRIES" && \
    if [[ -n "$BUILD_PIP_INDEX_URL" ]]; then export PIP_INDEX_URL="$BUILD_PIP_INDEX_URL"; fi && \
    git config --global --add safe.directory '*' && \
    python -m pip install -c /opt/pypto-src/build-constraints.txt \
        -r /opt/runtime-requirements.txt cmake ninja nanobind scikit-build-core && \
    python -m pip install --no-deps /tmp/ptoas/*.whl && \
    python -m pip install --no-deps --no-build-isolation -e /opt/pypto-src/runtime && \
    python -m pip install --no-deps --no-build-isolation -e /opt/pypto-src && \
    ptoas --version && \
    python -c 'from pypto.runtime.runtime_pin import check_runtime_pin; p=check_runtime_pin(); assert p.matches and not p.off_pin, p'
WORKDIR /opt/pypto-src
