# llama-basalt-next: Nevern1y/Basalt-Ampere-Next v0.3.0-beta.4 (independent Ampere fork
# of jesdga95/basalt with tuned sm_86 kernels). Uses the prebuilt linux-x64 release zip
# on the CUDA 13 runtime (needs cuBLAS + Python 3.12). Server: Start-Basalt-Next.sh /
# launch.py gateway (port 19940 default; expose /health, /v1). Cache/state in /data.
FROM docker.io/nvidia/cuda:13.0.1-runtime-ubuntu24.04 AS basalt-next
ARG NEXT_VERSION=v0.3.0-beta.4
RUN apt-get update \
    && apt-get install -y --no-install-recommends unzip ca-certificates curl python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/basalt-next /data \
    && curl -fsSL -o /tmp/next.zip "https://github.com/Nevern1y/Basalt-Ampere-Next/releases/download/${NEXT_VERSION}/Basalt-Ampere-Next-${NEXT_VERSION}-linux-x64.zip" \
    && unzip -q /tmp/next.zip -d /opt/basalt-next && rm /tmp/next.zip
ENV HOME=/data
EXPOSE 19940
ENTRYPOINT []
CMD ["/bin/bash", "/opt/basalt-next/Start-Basalt-Next.sh", "--help"]
