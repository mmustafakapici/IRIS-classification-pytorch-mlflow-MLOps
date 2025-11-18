FROM python:3.11-slim
WORKDIR /app

# ---- CPU-only torch ----
ARG TORCH_VERSION=2.3.1
RUN pip install --no-cache-dir torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/cpu

# Kalan bağımlılıklar
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY serve_api.py .
ENV MLFLOW_TRACKING_URI=http://mlflow:5000 PORT=8000 MODEL_URI=models:/iris_torch/Production
EXPOSE 8000
CMD ["uvicorn","serve_api:app","--host","0.0.0.0","--port","8000"]
