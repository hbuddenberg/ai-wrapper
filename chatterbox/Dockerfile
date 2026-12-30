FROM python:3.11-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# CUDA torch first so chatterbox-tts does not pull a CPU/other-CUDA wheel.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir \
    chatterbox-tts soundfile numpy fastapi "uvicorn[standard]" python-multipart

# Weights are NOT baked in: mount them read-only at /models/chatterbox.
ENV CHATTERBOX_MODEL_DIR=/models/chatterbox

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
