FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py dual_seed42.onnx frozen_settings.json ./

ENV ORT_THREADS=1
CMD exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080}
