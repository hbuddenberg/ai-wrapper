FROM python:3.11-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    ffmpeg libsndfile1 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
    faster-whisper \
    soundfile \
    numpy \
    scipy \
    resemblyzer \
    fastapi \
    "uvicorn[standard]" \
    yt-dlp

# Bake the default Whisper model so sidecar starts do not download it at runtime
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
