FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/huggingface HF_HUB_DISABLE_XET=1

# Türkçe karakter destekli PDF rapor üretimi için DejaVu yazı tipleri
RUN apt-get update && apt-get install -y --no-install-recommends \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY api/requirements.txt ./api/requirements.txt
COPY api/requirements-openvino.txt ./api/requirements-openvino.txt
RUN pip install --no-cache-dir -r api/requirements-openvino.txt

# Qwen3-1.7B modelini OpenVINO INT4 formatına dönüştür (düşük RAM + hızlı CPU çıkarımı)
RUN optimum-cli export openvino \
    --model Qwen/Qwen3-1.7B \
    --weight-format int4 \
    /opt/models/qwen3-1.7b-ov-int4 \
    && rm -rf /opt/huggingface

ENV HF_HUB_OFFLINE=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    MODEL_BACKEND=openvino \
    MODEL_NAME=Qwen/Qwen3-1.7B \
    OPENVINO_MODEL_DIR=/opt/models/qwen3-1.7b-ov-int4 \
    OPENVINO_DEVICE=CPU

COPY api ./api
COPY data ./data

EXPOSE 8000
CMD ["python", "-m", "api.app"]
