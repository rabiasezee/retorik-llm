FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/opt/huggingface HF_HUB_DISABLE_XET=1

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', allow_patterns=['*.json','*.safetensors','*.txt','*.jinja'])"

ENV HF_HUB_OFFLINE=1
COPY app.py .
EXPOSE 8000
CMD ["python", "app.py"]
