"""
FastAPI inference service for Iris classifier (PyTorch + MLflow).

Özellikler
----------
- Startup'ta MLflow Model Registry'den modeli yükler (retry'li).
- /health  : basit sağlık kontrolü
- /predict : tahmin (tek/batch)
- /metrics : Prometheus metrikleri
- CORS açık (Streamlit/Gradio gibi farklı portlardan erişim kolay)
"""

from __future__ import annotations

import os
import time
from typing import List

import numpy as np
import torch
import mlflow
import mlflow.pytorch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# ----------------------------- Konfig -------------------------------------- #
MODEL_URI = os.getenv("MODEL_URI", "models:/iris_torch/Production")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
PORT = int(os.getenv("PORT", "8000"))

# Retry ayarları (MLflow henüz hazır değilse bekle)
LOAD_RETRIES = int(os.getenv("LOAD_RETRIES", "60"))         # deneme sayısı
LOAD_RETRY_DELAY = float(os.getenv("LOAD_RETRY_DELAY", "2"))  # saniye

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

# ----------------------------- Prometheus ---------------------------------- #
REQ = Counter("inference_requests_total", "Toplam istek sayısı")
ERR = Counter("inference_errors_total", "Toplam hata sayısı")
LAT = Histogram("inference_latency_seconds", "Inference gecikmesi (sn)")
LOADED = Gauge("model_loaded", "Model yüklü (1) / değil (0)")

# ----------------------------- FastAPI ------------------------------------- #
app = FastAPI(title="Iris Torch API", version="1.0.0")

# CORS: UI'ler tarayıcıdan erişsin diye herkese izin veriyoruz
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    """4 özellikli satırlar: sepal length, sepal width, petal length, petal width."""
    instances: List[List[float]] = Field(..., min_items=1, description="Her satır 4 float içermeli.")

# Global model değişkeni
model = None  # type: ignore


def load_model_from_mlflow(uri: str, tries: int = LOAD_RETRIES, delay: float = LOAD_RETRY_DELAY):
    """
    MLflow tracking URI'yi ayarla ve modeli retry'li yükle.
    MLflow hazır değilse bir süre bekleyip tekrar dener.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    last_exc: Exception | None = None
    for _ in range(tries):
        try:
            m = mlflow.pytorch.load_model(uri).eval()
            return m
        except Exception as e:
            last_exc = e
            time.sleep(delay)
    # denemelere rağmen yüklenemediyse son hatayı fırlat
    raise last_exc or RuntimeError("Model yüklenemedi, sebep bilinmiyor.")


@app.on_event("startup")
def _startup():
    global model
    try:
        model = load_model_from_mlflow(MODEL_URI)
        LOADED.set(1.0)
    except Exception as e:
        # Model yüklenmeden servis kalkarsa health/predict uygun hata döndürsün
        LOADED.set(0.0)
        # FastAPI burada exception fırlatırsa app hiç başlamaz; o yüzden sadece log gibi davranıyoruz:
        print(f"[ERROR] Model yüklenemedi: {e}")


@app.get("/health")
def health():
    """Basit sağlık kontrolü."""
    return {"status": "ok", "model_loaded": bool(model)}


@app.post("/predict")
def predict(req: PredictRequest):
    """Batch veya tek örnek tahmini."""
    REQ.inc()
    t0 = time.time()

    try:
        if model is None:
            # Model hâlâ yüklenmemişse 503 ver
            raise HTTPException(status_code=503, detail="Model henüz yüklenmedi. Birkaç saniye sonra tekrar deneyin.")

        arr = np.array(req.instances, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise HTTPException(status_code=400, detail=f"Beklenen şekil (N,4), gelen: {arr.shape}")

        with torch.no_grad():
            logits = model(torch.from_numpy(arr))
            probs = torch.softmax(logits, dim=1).cpu().numpy()

        idx = probs.argmax(axis=1).tolist()
        labels = [CLASS_NAMES[i] for i in idx]
        return {"predictions": idx, "labels": labels, "probabilities": probs.tolist()}

    except HTTPException:
        ERR.inc()
        raise
    except Exception as e:
        ERR.inc()
        # İstemciye okunabilir mesaj
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        LAT.observe(time.time() - t0)


@app.get("/metrics")
def metrics():
    """Prometheus metrikleri."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
