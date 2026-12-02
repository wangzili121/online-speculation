ARG PYPTO_BASE_IMAGE
FROM ${PYPTO_BASE_IMAGE}
COPY qwen/ /opt/orthrus/qwen/
COPY learner/ /opt/orthrus/learner/
COPY prepare_data.py benchmark.py convert_head.py device_probe.py modelscope-shards.json /opt/orthrus/
COPY container-start.sh /opt/orthrus/
RUN chmod -R a+rX /opt/orthrus && chmod a+r /opt/runtime-env.sh
WORKDIR /output
ENTRYPOINT ["/bin/bash", "/opt/orthrus/container-start.sh"]
CMD ["--help"]
