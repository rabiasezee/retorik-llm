FROM python:3.12-slim

WORKDIR /app

# Türkçe karakter destekli PDF üretimi için DejaVu yazı tipleri
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt ./api/requirements.txt
COPY api/requirements-local.txt ./api/requirements-local.txt
RUN pip install --no-cache-dir -r api/requirements-local.txt

COPY api ./api
COPY data ./data

ENV PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    MODEL_BACKEND=transformers \
    MODEL_NAME=Qwen/Qwen3-1.7B \
    MODEL_DTYPE=bfloat16 \
    HF_LOCAL_ONLY=true

EXPOSE 8000
CMD ["python", "-m", "api.app"]
