# Stage 1: build wheels
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

# Node 22+ for the Claude Code ACP adapter (Debian ships Node 20)
FROM docker.io/library/node:22-trixie-slim AS node

# Stage 2: minimal runtime with the podman remote client
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends podman libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
# The ACP adapter that serves Claude Code over ACP (pinned).
ARG CLAUDE_AGENT_ACP_VERSION=0.113.0
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && npm install -g --omit=dev "@agentclientprotocol/claude-agent-acp@${CLAUDE_AGENT_ACP_VERSION}" \
    && npm cache clean --force
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels
COPY main.py acp_proxy.py audio.py catalog.py ctxlimits.py taxonomy.py cli_providers.toml ./
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
