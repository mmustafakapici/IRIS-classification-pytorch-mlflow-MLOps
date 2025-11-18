# ==== Iris MLOps (Docker-only) ====
# Quick:
#   make build        # tüm imajları kur (pip install içeride)
#   make up-mlflow    # sadece MLflow
#   make train        # eğitimi container içinde çalıştır
#   make promote      # en son modeli Production'a geçir
#   make up           # API+Prometheus+Grafana
#   make up-ui        # Streamlit+Gradio
#   make quickstart   # mlflow -> train -> promote -> up -> up-ui -> predict -> banner
#   make run          # sadece servisler (Production model zaten varsa)

DC ?= docker compose
CURL ?= curl

API_URL ?= http://localhost:8000
MLFLOW_TRACKING_URI ?= http://mlflow:5000
MODEL_NAME ?= iris_torch
MODEL_STAGE ?= Production
PAYLOAD ?= {"instances":[[5.1,3.5,1.4,0.2],[6.1,3.0,4.6,1.4]]}

.PHONY: help

help:
	@echo
	@echo "Iris MLOps (Docker-only) commands"
	@echo "Usage: make <target>"
	@echo
	@echo "  fresh               Full clean build & run: down -v -> build --no-cache -> mlflow -> train -> promote -> up -> up-ui -> predict -> banner"
	@echo "  quickstart          mlflow -> train -> promote -> up -> up-ui -> predict -> banner"
	@echo "  run                 Only start services (requires existing Production model)"
	@echo "  build               Build images (cached)"
	@echo "  build-clean         Build images (no cache)"
	@echo "  up-mlflow           Start only MLflow server"
	@echo "  up                  Start API + Prometheus + Grafana"
	@echo "  up-ui               Start Streamlit + Gradio UIs"
	@echo "  train               Run training"
	@echo "  promote             Promote latest model to Production"
	@echo "  health              API health check"
	@echo "  predict             Sample prediction call"
	@echo "  down                Stop all"
	@echo "  down-v              Stop all and remove volumes"
	@echo "  banner              Print endpoint URLs"
	@echo "  logs-*              Follow logs (api/mlflow/prom/grafana/ui)"
	@echo

# --- Full reset ---
.PHONY: fresh
fresh:
	-@$(DC) down -v
	$(MAKE) build-clean
	$(MAKE) up-mlflow
	$(MAKE) train
	$(MAKE) promote
	$(MAKE) up
	$(MAKE) up-ui
	$(MAKE) predict
	$(MAKE) banner

# --- Build ---
.PHONY: build build-clean
build:
	$(DC) build trainer api ui_streamlit ui_gradio
build-clean:
	$(DC) build --no-cache trainer api ui_streamlit ui_gradio

# --- Infra ---
.PHONY: up-mlflow up up-ui ps down down-v
up-mlflow: ; $(DC) up -d mlflow
up:        ; $(DC) up -d api prometheus grafana
up-ui:     ; $(DC) up -d ui_streamlit ui_gradio
ps:        ; $(DC) ps
down:      ; $(DC) down
down-v:    ; $(DC) down -v

# --- Train & Registry ---
.PHONY: train promote
train:
	$(DC) run --rm -e MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) trainer python train.py
promote:
	$(DC) run --rm \
		-e MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) \
		-e MODEL_NAME=$(MODEL_NAME) \
		-e MODEL_STAGE=$(MODEL_STAGE) \
		trainer python promote.py

# --- Quick paths ---
.PHONY: quickstart run check-production
quickstart: up-mlflow train promote up up-ui predict banner
run: up-mlflow check-production up up-ui health banner
check-production:
	$(DC) run --rm \
		-e MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) \
		-e MODEL_NAME=$(MODEL_NAME) \
		-e MODEL_STAGE=$(MODEL_STAGE) \
		trainer python -c "import os,sys; from mlflow.tracking import MlflowClient; c=MlflowClient(tracking_uri=os.getenv('MLFLOW_TRACKING_URI')); name=os.getenv('MODEL_NAME'); stage=os.getenv('MODEL_STAGE','Production'); lst=c.get_latest_versions(name, stages=[stage]); sys.exit(0) if lst else sys.exit(f'No Production version for {name}')"

# --- Smoke tests ---
.PHONY: health
health:
	@echo GET $(API_URL)/health
ifeq ($(OS),Windows_NT)
	-@powershell -NoProfile -Command "Invoke-RestMethod -Uri '$(API_URL)/health' -Method Get | ConvertTo-Json -Depth 5"
else
	-@$(CURL) -s "$(API_URL)/health"
endif
	@echo

.PHONY: predict
predict:
	@echo POST $(API_URL)/predict
ifeq ($(OS),Windows_NT)
	-@powershell -NoProfile -Command "$$body = @{instances = @(@(5.1,3.5,1.4,0.2), @(6.1,3.0,4.6,1.4))} | ConvertTo-Json; Invoke-RestMethod -Uri '$(API_URL)/predict' -Method Post -Body $$body -ContentType 'application/json' | ConvertTo-Json -Depth 5"
else
	-@$(CURL) -s -X POST "$(API_URL)/predict" \
	   -H "Content-Type: application/json" \
	   -d '{"instances":[[5.1,3.5,1.4,0.2],[6.1,3.0,4.6,1.4]]}'
endif
	@echo

# --- Logs ---
.PHONY: logs-api logs-mlflow logs-prom logs-grafana logs-ui
logs-api:     ; $(DC) logs -f api
logs-mlflow:  ; $(DC) logs -f mlflow
logs-prom:    ; $(DC) logs -f prometheus
logs-grafana: ; $(DC) logs -f grafana
logs-ui:      ; $(DC) logs -f ui_streamlit ui_gradio

# --- Banner ---
.PHONY: banner
banner:
	@echo
	@echo "================== ENDPOINTS =================="
	@echo "MLflow UI     : http://localhost:5000"
	@echo "API           : $(API_URL)"
	@echo "Streamlit UI  : http://localhost:8501"
	@echo "Gradio UI     : http://localhost:7860"
	@echo "Prometheus    : http://localhost:9090"
	@echo "Grafana       : http://localhost:3000  (admin / admin)"
	@echo "================================================="
	@echo "Next: try -> make predict   or open the UIs above"
	@echo
