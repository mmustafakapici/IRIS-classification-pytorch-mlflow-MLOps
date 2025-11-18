# Iris MLOps — Minimal example

Küçük, üretim-benzeri bir MLOps örneği: PyTorch ile Iris sınıflandırma modeli eğitme, MLflow Model Registry ile versiyonlama, ve FastAPI tabanlı bir inference servisi ile Streamlit/Gradio arayüzleri.

Copyright (c) 2025 Muhammed Mustafa KAPICI. Licensed under the MIT License - see the `LICENSE` file for details.

## Öne çıkanlar

- MLflow server (SQLite backend) ile model kayıt ve artefakt depolama
- Trainer: PyTorch küçük MLP modeli, eğitim + model kayıt
- Promote: En son modeli hedef stage'e (ör. Production) geçirir
- API: FastAPI + Prometheus metrikleri ile inference
- UI: Streamlit ve Gradio örnek uygulamaları
- Docker + docker-compose ile kolay kurulum

## Klasör yapısı

- `docker-compose.yml` : Tüm servisleri tanımlar (mlflow, trainer, api, ui_streamlit, ui_gradio, prometheus, grafana)
- `Makefile` : Yaygın görevler (build, up, train, promote, quickstart, predict, logs...)
- `trainer/` : `train.py`, `promote.py`, Dockerfile, bağımlılıklar
- `api/` : `serve_api.py`, Dockerfile, requirements
- `ui/streamlit` : Streamlit uygulaması
- `ui/gradio` : Gradio uygulaması

## Hızlı başlat (Docker, önerilen)

1. Tüm imajları derleyip servisleri ayağa kaldırmak için (örnek):

   make fresh

   veya adım adım:

   1. MLflow'u başlat: `make up-mlflow`
   2. Eğitimi çalıştır: `make train`
   3. En son modeli Production'a geçir: `make promote`
   4. API + monitoring: `make up`
   5. UI'ları başlat: `make up-ui`

2. Servis URL'leri (Makefile `banner` çıktısı):

   - MLflow UI: http://localhost:5000
   - API: http://localhost:8000
   - Streamlit: http://localhost:8501
   - Gradio: http://localhost:7860
   - Prometheus: http://localhost:9090
   - Grafana: http://localhost:3000 (admin/admin)

## API

- Sağlık: `GET /health`
- Tahmin: `POST /predict` - JSON payload: `{ "instances": [[...],[...]] }` (her satır 4 float)
- Prometheus: `GET /metrics`

API FastAPI üzerinde çalışır. `api/serve_api.py` içinde MLflow Model Registry'den `models:/iris_torch/Production` URI'siyle modeli yükler. Model yüklenmezse servis 503 dönebilir; `LOAD_RETRIES` ve `LOAD_RETRY_DELAY` ile retry davranışı kontrol edilebilir.

Örnek `curl` isteği (Makefile `predict` hedefi de bunu yapar):

```
POST http://localhost:8000/predict
Content-Type: application/json

{ "instances": [[5.1,3.5,1.4,0.2],[6.1,3.0,4.6,1.4]] }
```

Yanıt örneği:

```
{ "predictions": [0,1], "labels": ["setosa","versicolor"], "probabilities": [[...],[...]] }
```

## Bağımlılıklar

- Python 3.11
- Torch (CPU wheel is installed in Dockerfiles)
- mlflow (2.16.2 pinned)
- fastapi, uvicorn, prometheus-client, pandas, numpy
- trainer için scikit-learn, matplotlib
- UI için streamlit veya gradio

Not: Dockerfile'larda CPU-only PyTorch tekerlekleri pip ile yüklenir.

## Ortam değişkenleri

- `MLFLOW_TRACKING_URI` — MLflow server adresi (ör. `http://mlflow:5000`)
- `MODEL_NAME` — Kayıtlı model adı (varsayılan: `iris_torch`)
- `MODEL_STAGE` — Promote için hedef stage (varsayılan: `Production`)
- `MODEL_URI` — API'nin yükleyeceği model URI (varsayılan `models:/iris_torch/Production`)
- `PORT` — API/Gradio/Streamlit portları Dockerfile içinde ayarlı

## Geliştirme notları

- Lokal geliştirme için doğrudan `python trainer/train.py` çalıştırılabilir ama MLflow endpoint'i ayarlanmalıdır (`MLFLOW_TRACKING_URI`).
- `Makefile` birçok yardımcı hedef sağlar (build, train, promote, up, up-ui, predict, health, logs-\*).
- `api/serve_api.py` Prometheus metriklerini expose eder; Prometheus config `prometheus.yml` içinde tanımlanmıştır.

## Eksikler / Dikkat edilmesi gerekenler

- Model artefaktları MLflow içinde saklanır; repo içinde model dosyası yok. CI veya manuel eğitim adımı gereklidir.
- Docker imajları ve MLflow sunucusu için yeterli disk alanı ve ağ ayarları sağlanmalı.
- Bu repo örnek ve eğitim amaçlıdır; gerçek üretim dağıtımlarında güvenlik, ölçekleme, izleme ve gizli yönetimi ekleyin.

## Lisans

Bu proje MIT lisansı ile lisanslanmıştır — ayrıntılar için kök dizindeki `LICENSE` dosyasına bakın.
