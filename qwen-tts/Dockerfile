FROM localhost/f5-tts:gpu

RUN pip install --no-cache-dir --no-deps peft \
    && pip install --no-cache-dir sox onnxruntime "transformers==4.57.3" \
    && pip install --no-cache-dir --no-deps qwen-tts

WORKDIR /app
COPY train_sft.py /app/train_sft.py
COPY server.py /app/server.py

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
