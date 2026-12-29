# llama-seppia: sfumato-ai/seppia, bare-metal C++20/CUDA engine (no GGML). Release
# tarball ships sm_86/89/120 fatbins plus libcudart/libcublasLt; libcuda comes from
# the host driver via CDI. License: BUSL-1.1 (evaluation use).
FROM docker.io/nvidia/cuda:12.8.1-base-ubuntu24.04
ARG SEPPIA_VERSION=v0.8.7
ARG SEPPIA_ASSET=seppia-linux-x86_64-cu128.tar.gz
ARG SEPPIA_SHA256=b94eec17bfd21369915b1307ba683415175f1f3792e0c9805b804d31ae6a8032
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /tmp/seppia.tgz \
       "https://github.com/sfumato-ai/seppia/releases/download/${SEPPIA_VERSION}/${SEPPIA_ASSET}" \
    && echo "${SEPPIA_SHA256}  /tmp/seppia.tgz" | sha256sum -c - \
    && mkdir -p /opt/seppia && tar xzf /tmp/seppia.tgz -C /opt/seppia && rm /tmp/seppia.tgz \
    && ln -s /opt/seppia/bin/seppia /usr/local/bin/seppia
ENV LD_LIBRARY_PATH=/opt/seppia/lib SEPPIA_QCACHE_DIR=/cache/qcache
VOLUME /cache
EXPOSE 8003
ENTRYPOINT []
CMD ["seppia", "serve", "--help"]
