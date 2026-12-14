FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    DEVICE=cuda \
    DTYPE=bfloat16 \
    ASR_MODEL_PATH=/models/qwen3-asr-1.7b \
    ALIGNER_MODEL_PATH=/models/qwen3-forcedaligner-0.6b \
    CHUNK_SECONDS=30 \
    PORT=8080 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt

COPY app ./app

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
