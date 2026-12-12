# MLOps Retraining Pipeline - Makefile

.PHONY: help install install-dev test test-unit test-integration lint format type-check clean \
	docker-build docker-core docker-full docker-down docker-logs demo train api smoke \
	pipeline reload-api check-demo-env

help:
	@echo "MLOps Retraining Pipeline"
	@echo ""
	@echo "Setup:"
	@echo "  install / install-dev"
	@echo ""
	@echo "Train & Serve:"
	@echo "  train          Train model locally (models/ + metadata.json)"
	@echo "  pipeline       Full local pipeline (force retrain + deploy/reload)"
	@echo "  api            Start FastAPI locally"
	@echo "  reload-api     POST /model/reload on running API"
	@echo "  smoke          Health + predict smoke test"
	@echo "  demo           train + docker-core + reload + smoke"
	@echo ""
	@echo "Docker:"
	@echo "  docker-core / docker-full / docker-down / docker-logs"
	@echo ""
	@echo "Quality:"
	@echo "  test / test-unit / test-integration"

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

# Full task graph without Airflow (writes models/ and tries API reload)
pipeline:
	mkdir -p models data/raw data/processed reports
	python scripts/run_pipeline.py --force-retrain

api:
	python -m uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

reload-api:
	@echo "Reloading model on $${SERVING_BASE_URL:-http://localhost:8000} ..."
	@curl -sf -X POST "${SERVING_BASE_URL:-http://localhost:8000}/model/reload" -H "Content-Type: application/json"
	@echo ""

smoke:
	bash scripts/smoke_api.sh $${BASE_URL:-http://localhost:8000}

# Train, start core stack, hot-reload API with new artifacts, smoke-test
demo: docker-core
	@echo "Waiting for MLflow tracking server..."
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36; do \
		curl -sf http://localhost:5000/health && echo && break || sleep 5; \
	done
	@curl -sf http://localhost:5000/health >/dev/null || (echo "MLflow is not healthy — check: make docker-logs"; exit 1)
	@echo "Training model in the Python 3.10 Docker training image..."
	@docker compose -f docker/docker-compose.yml --profile training run --build --rm trainer
	@echo ""
	@echo "Reloading API with freshly trained model..."
	@$(MAKE) reload-api
	@echo ""
	@echo "Running API smoke test..."
	@bash scripts/smoke_api.sh http://localhost:8000
	@echo ""
	@echo "Core stack is up:"
	@echo "  API:        http://localhost:8000/docs"
	@echo "  MLflow:     http://localhost:5000"
	@echo "  Prometheus: http://localhost:9090"
	@echo "  Grafana:    http://localhost:3000 (credentials in .env)"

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
check-demo-env:
	@test -f .env || (echo "Missing .env — copy .env.example to .env and set unique credentials"; exit 1)
	@! grep -q "replace-with-" .env || (echo "Replace placeholder credentials in .env before starting Docker"; exit 1)

docker-build: check-demo-env
	docker compose -f docker/docker-compose.yml --profile core build

docker-core: check-demo-env
	mkdir -p models logs data/raw data/processed
	docker compose -f docker/docker-compose.yml --profile core up -d --build
	@echo "Waiting for API health..."
	@for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do \
		curl -sf http://localhost:8000/health && echo && break || sleep 4; \
	done
	@curl -sf http://localhost:8000/health >/dev/null || (echo "API did not become reachable — check: make docker-logs"; exit 1)
	@echo ""

docker-full: check-demo-env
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
