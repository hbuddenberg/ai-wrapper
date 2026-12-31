FROM docker.io/nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.6" \
    MAX_JOBS=4

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    software-properties-common ca-certificates curl \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    python3.11 python3.11-dev python3.11-venv \
    build-essential ninja-build ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && curl -fsSL https://bootstrap.pypa.io/get-pip.py | python3.11

RUN python3.11 -m pip install --no-cache-dir --upgrade pip packaging setuptools wheel \
    && python3.11 -m pip install --no-cache-dir torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 \
    && python3.11 -m pip install --no-cache-dir \
    git+https://github.com/huggingface/transformers.git \
    zyphra-textnorm \
    safetensors \
    soundfile \
    numpy \
    fastapi \
    "uvicorn[standard]" \
    python-multipart \
    soxr \
    flash-linear-attention \
    && python3.11 -m pip install --no-cache-dir --no-build-isolation causal-conv1d

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["python3.11", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
