FROM python:3.11-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ffmpeg libsndfile1 ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir \
    git+https://github.com/huggingface/transformers.git \
    zyphra-textnorm \
    safetensors \
    soundfile \
    numpy \
    fastapi \
    "uvicorn[standard]" \
    python-multipart

RUN pip install --no-cache-dir soxr

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
