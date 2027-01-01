FROM localhost/seed-vc:gpu

RUN git clone --depth 1 https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git /opt/RVC

# Install RVC v2 inference + training dependencies on top of the shared PyTorch 2.4.0 + FastAPI base.
RUN pip install --no-cache-dir \
    faiss-cpu praat-parselmouth pyworld transformers

ENV PYTHONPATH=/opt/RVC
# Base pretrained weights (ContentVec / RMVPE / pretrained_v2) live at /models/rvc;
# per-voice trained checkpoints live under /voices/<voice_id>/rvc/.
ENV RVC_MODEL_DIR=/models/rvc
ENV HF_HOME=/models/rvc/hf_cache

WORKDIR /app
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
