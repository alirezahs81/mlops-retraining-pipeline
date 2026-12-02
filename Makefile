# MLOps Retraining Pipeline - Makefile

.PHONY: help install install-dev test test-unit test-integration lint format type-check clean \
	docker-build docker-core docker-full docker-down docker-logs demo train api smoke

help:
	@echo "MLOps Retraining Pipeline"
	@echo ""
	@echo "Setup:"
	@echo "  install / install-dev"
	@echo ""
	@echo "Train & Serve:"
	@echo "  train          Train model locally (writes models/latest_model.joblib + metadata.json)"
	@echo "  api            Start FastAPI locally"
	@echo "  smoke          Hit /health and /predict (BASE_URL optional)"
	@echo "  demo           train + core Docker stack + smoke"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   Build serving image"
	@echo "  docker-core    Up core stack (api, mlflow, prometheus, grafana)"
	@echo "  docker-full    Up full stack (+ Airflow)"
	@echo "  docker-down    Stop all"
	@echo "  docker-logs    Tail logs"
	@echo ""
	@echo "Quality:"
	@echo "  test / test-unit / test-integration / lint / format"

# ===========================================
# Setup
# ===========================================
install:
	pip install --upgrade pip
	pip install -e .

install-dev:
	pip install --upgrade pip
	pip install -e ".[dev]"
	pre-commit install || true

# ===========================================
# Training & local serve
# ===========================================
train:
	mkdir -p models data/raw data/processed reports
	python -c "from src.config import load_config; from src.data.ingestion import DataIngestion; from src.models.trainer import ModelTrainer; \
config=load_config('configs/config.yaml'); \
ing=DataIngestion(config.data); \
Xtr,Xte,ytr,yte=ing.run_ingestion_pipeline('credit-g'); \
r=ModelTrainer(config).train(Xtr,ytr,Xte,yte,run_name='makefile_train'); \
print('run_id=', r['run_id']); print('val=', r.get('val_metrics')); print('metadata=', r.get('metadata',{}).get('model_name'))"

api:
	python -m uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

smoke:
	bash scripts/smoke_api.sh $${BASE_URL:-http://localhost:8000}

# Train then bring up the lightweight core stack and smoke-test
demo: train docker-core
	@echo ""
	@echo "Running API smoke test..."
	@bash scripts/smoke_api.sh http://localhost:8000 || true
	@echo ""
	@echo "Core stack is up:"
	@echo "  API:        http://localhost:8000/docs"
	@echo "  MLflow:     http://localhost:5000"
	@echo "  Prometheus: http://localhost:9090"
	@echo "  Grafana:    http://localhost:3000 (admin/admin)"

# ===========================================
# Testing & quality
# ===========================================
test:
	pytest -v

test-unit:
	pytest -v tests/unit

test-integration:
	pytest -v tests/integration

lint:
	ruff check src/ tests/

format:
	black src/ tests/
	ruff check --fix src/ tests/ || true

type-check:
	mypy src/ || true

# ===========================================
# Docker
# ===========================================
docker-build:
	docker compose -f docker/docker-compose.yml --profile core build\n
docker-core:
	mkdir -p models logs data/raw data/processed
	docker compose -f docker/docker-compose.yml --profile core up -d --build
	@echo "Waiting for API health..."
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
		curl -sf http://localhost:8000/health && echo && break || sleep 4; \
	done
	@curl -s http://localhost:8000/health || echo "API not healthy yet — check: make docker-logs"
	@echo ""

docker-full:
	mkdir -p models logs data/raw data/processed
	docker compose -f docker/docker-compose.yml --profile full up -d --build

docker-down:
	docker compose -f docker/docker-compose.yml --profile core --profile full down

docker-down-v:
	docker compose -f docker/docker-compose.yml --profile core --profile full down -v

docker-logs:
	docker compose -f docker/docker-compose.yml --profile core logs -f

docker-ps:
	docker compose -f docker/docker-compose.yml --profile core --profile full ps

# ===========================================
# Maintenance
# ===========================================
clean:
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ .coverage htmlcov/ .mypy_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

clean-models:
	rm -rf models/*
	mkdir -p models
	touch models/.gitkeep

clean-all: clean clean-models
	docker compose -f docker/docker-compose.yml --profile core --profile full down -v --remove-orphans || true
