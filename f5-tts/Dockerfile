FROM python:3.11-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    git ffmpeg libsndfile1 sox libsox-fmt-mp3 curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir \
    accelerate cached_path click ema_pytorch hydra-core jieba librosa \
    matplotlib num2words==0.5.13 "numpy<2" pydub "pydantic<2.11" pypinyin \
    safetensors soundfile tomli torchdiffeq tqdm transformers \
    transformers_stream_generator vocos x_transformers einops einx \
    fastapi "uvicorn[standard]" \
    && pip install --no-cache-dir --no-deps git+https://github.com/SWivid/F5-TTS.git \
    && pip install --no-cache-dir rjieba wandb datasets unidecode

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
