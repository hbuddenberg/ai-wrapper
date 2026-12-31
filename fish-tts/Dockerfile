FROM python:3.10-slim

# portaudio19-dev: fish-speech's pyproject pulls pyaudio, which needs PortAudio headers to build.
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    git ffmpeg libsndfile1 gcc g++ portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

# CUDA torch first so fish-speech does not pull a CPU/other-CUDA wheel.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# Fish Speech / OpenAudio from source. Upstream ships a pyproject.toml (no
# requirements.txt on current main); install requirements.txt only if present.
RUN git clone --recursive --depth 1 https://github.com/fishaudio/fish-speech.git /opt/fish-speech \
    && cd /opt/fish-speech \
    && if [ -f requirements.txt ]; then \
         pip install --no-cache-dir -r requirements.txt \
           --extra-index-url https://download.pytorch.org/whl/cu124; \
       fi \
    && pip install --no-cache-dir -e . --extra-index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir \
    fastapi "uvicorn[standard]" soundfile numpy python-multipart

# Weights are NOT baked in: mount them read-only at /models/fish-tts
# (e.g. openaudio-s1-mini: model.pth, codec.pth, config.json, tokenizer files).
ENV FISH_MODEL_DIR=/models/fish-tts

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
