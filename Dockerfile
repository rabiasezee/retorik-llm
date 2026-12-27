
FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from transformers import pipeline; pipeline('text-generation', model='Qwen/Qwen2.5-0.5B-Instruct')"

COPY app.py .

EXPOSE 8000

CMD ["python", "app.py"]
