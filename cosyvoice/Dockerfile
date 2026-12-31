FROM python:3.10-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    git ffmpeg libsndfile1 gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --recursive --depth 1 --shallow-submodules \
    https://github.com/FunAudioLLM/CosyVoice.git /opt/CosyVoice

# CUDA torch pinned to the cu121 wheels the CosyVoice requirements expect.
RUN pip install --no-cache-dir torch==2.3.1 torchaudio==2.3.1 \
    && grep -viE '^(tensorrt|deepspeed|gradio|openai-whisper|lightning|diffusers|matplotlib|tensorboard|x-transformers|modelscope|onnxruntime-gpu|pyworld|grpcio-tools)' /opt/CosyVoice/requirements.txt > /tmp/cosyvoice-req.txt \
    && pip install --no-cache-dir -r /tmp/cosyvoice-req.txt \
    && pip install --no-cache-dir \
    fastapi "uvicorn[standard]" soundfile numpy python-multipart onnxruntime==1.18.0

# Extra runtime deps imported by cosyvoice.cli (not in the filtered requirements)
# pyworld is only imported by cosyvoice.dataset.processor (not the cli path); whisper IS imported by cli/frontend.py
RUN pip install --no-cache-dir "setuptools<81" wheel && pip install --no-cache-dir --no-build-isolation openai-whisper==20231117
RUN pip install --no-cache-dir diffusers==0.29.0 x-transformers==2.11.24
RUN pip install --no-cache-dir lightning==2.2.4 matplotlib==3.7.5 modelscope==1.20.0
RUN pip install --no-cache-dir cython && pip install --no-cache-dir --no-build-isolation pyworld==0.3.4

ENV PYTHONPATH=/opt/CosyVoice:/opt/CosyVoice/third_party/Matcha-TTS
# Weights are NOT baked in: mount them read-only at /models/cosyvoice.
ENV COSYVOICE_MODEL_DIR=/models/cosyvoice

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
