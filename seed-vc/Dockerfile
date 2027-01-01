FROM python:3.10-slim

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    git ffmpeg libsndfile1 gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/Plachtaa/seed-vc.git /opt/Seed-VC

# Install CUDA-enabled PyTorch 2.4.0 matching Seed-VC requirements in its own layer.
RUN pip install --no-cache-dir torch==2.4.0 torchaudio==2.4.0

# Filter out GUI, evaluation, and nightly torch lines before installing remaining dependencies.
RUN grep -viE '^(--pre|torch|torchvision|torchaudio|gradio|FreeSimpleGUI|sounddevice|jiwer|resemblyzer|modelscope|funasr)' /opt/Seed-VC/requirements.txt > /tmp/seedvc-req.txt \
    && pip install --no-cache-dir -r /tmp/seedvc-req.txt \
    && pip install --no-cache-dir \
    matplotlib==3.8.4 torchfcpe fastapi "uvicorn[standard]" python-multipart

ENV PYTHONPATH=/opt/Seed-VC
# Weights are NOT baked in: mount them at /models/seed-vc.
ENV SEEDVC_MODEL_DIR=/models/seed-vc
ENV HF_HOME=/models/seed-vc/hf_cache

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
