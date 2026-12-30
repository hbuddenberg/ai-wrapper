FROM python:3.10-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    git ffmpeg libsndfile1 gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --recursive --depth 1 --shallow-submodules \
    https://github.com/FunAudioLLM/CosyVoice.git /opt/CosyVoice

# CUDA torch first so requirements.txt does not pull a CPU/other-CUDA wheel.
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r /opt/CosyVoice/requirements.txt \
    && pip install --no-cache-dir \
    fastapi "uvicorn[standard]" soundfile numpy python-multipart

ENV PYTHONPATH=/opt/CosyVoice:/opt/CosyVoice/third_party/Matcha-TTS
# Weights are NOT baked in: mount them read-only at /models/cosyvoice.
ENV COSYVOICE_MODEL_DIR=/models/cosyvoice

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
