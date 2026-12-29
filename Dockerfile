FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/huggingface HF_HUB_DISABLE_XET=1

# Türkçe karakter destekli PDF rapor üretimi için DejaVu yazı tipleri
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Temel modeli imaj içine göm (çalışma zamanında internet gerektirmez)
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"

ENV HF_HUB_OFFLINE=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    MODEL_BACKEND=transformers \
    MODEL_NAME=Qwen/Qwen3-1.7B \
    MODEL_DTYPE=bfloat16 \
    HF_LOCAL_ONLY=true

COPY api ./api
COPY data ./data

EXPOSE 8000
CMD ["python", "-m", "api.app"]
