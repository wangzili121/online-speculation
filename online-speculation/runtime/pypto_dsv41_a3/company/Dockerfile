ARG BASE_IMAGE
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root
WORKDIR /opt/orthrus-a3
ENV PYPTO_HOME=/opt/pypto \
    PYPTO_SRC=/opt/orthrus-a3/pypto \
    PYPTO_LIB_SRC=/opt/orthrus-a3/pypto-lib \
    PYPTO_LIB_ROOT=/opt/orthrus-a3/pypto-lib \
    PYPTO_PLATFORM=a2a3 \
    PYPTO_MOTD_SHOWN=1 \
    CMAKE_BUILD_TYPE=Release \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    BASH_ENV=/dev/null \
    PYTHONPATH=/opt/orthrus-a3/pypto/python:/opt/orthrus-a3/pypto-lib

COPY pypto ./pypto
COPY toolchain.env runtime-release.patch runtime-1122-callable-slots.patch \
    runtime-1122-manifest.patch pypto-1122-stacked-nz.patch cache-pto-isa.sh ./
COPY ptoas-*.whl /tmp/
RUN set -e; source ./toolchain.env; \
    test "$(git -C pypto rev-parse HEAD)" = "$PYPTO_REV"; \
    test "$(git -C pypto/runtime rev-parse HEAD)" = "$SIMPLER_REV"; \
    git -C pypto apply /opt/orthrus-a3/pypto-1122-stacked-nz.patch; \
    for patch in runtime-release.patch runtime-1122-callable-slots.patch runtime-1122-manifest.patch; do \
      git -C pypto/runtime apply "/opt/orthrus-a3/$patch"; \
    done; \
    source /opt/pypto/bin/pypto-activate.sh; \
    uv pip install --python /opt/pypto/venv/bin/python \
      -c "$PYPTO_SRC/build-constraints.txt" cmake ninja nanobind scikit-build-core; \
    uv pip install --offline --no-deps --force-reinstall \
      --python /opt/pypto/ptoas/bin/python /tmp/ptoas-*.whl; \
    PYPTO_RUNTIME_BUILD_TARGETS=build_package_a2a3 PYPTO_BUILD_JOBS=8 \
      bash "$PYPTO_SRC/docker/scripts/pypto-build"; \
    cp "$PYPTO_SRC/docker/scripts/pypto-activate.sh" /opt/pypto/bin/pypto-activate.sh; \
    source /opt/pypto/bin/pypto-activate.sh; \
    bash ./cache-pto-isa.sh

COPY sources/pypto-lib ./pypto-lib
COPY sources/serving ./DeepSeek-V4.1-Flash-A3
COPY sources/commits.env ./commits.env
COPY study ./study
COPY start-serving.sh run-cloud.sh /opt/orthrus/
RUN set -e; source /opt/pypto/bin/pypto-activate.sh; \
    uv pip install --python /opt/pypto/venv/bin/python \
      -r DeepSeek-V4.1-Flash-A3/pypto-serving-deepseek-v4.1-flash-a3/requirements.txt; \
    bash -n /opt/orthrus/start-serving.sh; \
    bash -n /opt/orthrus/run-cloud.sh
ENTRYPOINT []
CMD ["bash", "/opt/orthrus/run-cloud.sh"]
