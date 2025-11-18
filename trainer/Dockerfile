FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# ---- CPU-only torch ----
ARG TORCH_VERSION=2.3.1
RUN pip install --no-cache-dir torch==${TORCH_VERSION} --index-url https://download.pytorch.org/whl/cpu

# Kalan bağımlılıklar
COPY requirements-trainer.txt .
RUN pip install --no-cache-dir -r requirements-trainer.txt

COPY train.py promote.py ./
ENV MLFLOW_TRACKING_URI=http://mlflow:5000
CMD ["python","train.py"]
