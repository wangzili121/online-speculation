ARG PYPTO_BASE_IMAGE
FROM ${PYPTO_BASE_IMAGE}
ARG QWEN_PIN
ARG NATIVE_PIN
ARG LEARNER_PIN
ARG GDN_PREFILL_PATCH
ARG VERIFIER_ROWS=4
ENV ORTHRUS_EVAL_QWEN_PIN=${QWEN_PIN} \
    ORTHRUS_EVAL_GDN_PREFILL_PATCH=${GDN_PREFILL_PATCH} \
    ORTHRUS_EVAL_NATIVE_PIN=${NATIVE_PIN} \
    ORTHRUS_EVAL_LEARNER_PIN=${LEARNER_PIN} \
    ORTHRUS_EVAL_VERIFIER_ROWS=${VERIFIER_ROWS}
COPY qwen/ /opt/orthrus/qwen/
COPY native/ /opt/orthrus/native/
COPY learner/ /opt/orthrus/learner/
COPY prepare_data.py benchmark.py convert_head.py device_probe.py modelscope-shards.json /opt/orthrus/
COPY container-start.sh /opt/orthrus/
RUN chmod -R a+rX /opt/orthrus && chmod a+r /opt/runtime-env.sh
WORKDIR /output
ENTRYPOINT ["/bin/bash", "/opt/orthrus/container-start.sh"]
CMD ["--help"]
