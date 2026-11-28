# MLOps Retraining Pipeline - Makefile
# Common development tasks

.PHONY: help install install-dev test test-unit test-integration lint format type-check clean docker-build docker-up docker-down airflow-init mlflow-ui

# Default target
help:
	@echo "MLOps Retraining Pipeline - Available Commands:"
	@echo ""
	@echo "Setup:"
	@echo "  install        Install production dependencies"
	@echo "  install-dev    Install development dependencies"
	@echo "  airflow-init   Initialize Airflow database"
	@echo ""
	@echo "Development:"
	@echo "  test           Run all tests"
	@echo "  test-unit      Run unit tests only"
	@echo "  test-integration Run integration tests only"
	@echo "  lint           Run linting (ruff)"
	@echo "  format         Format code (black + ruff)"
	@echo "  type-check     Run type checking (mypy)"
	@echo "  pre-commit     Run pre-commit hooks"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   Build Docker images"
	@echo "  docker-up      Start all services with docker-compose"
	@echo "  docker-down    Stop all services"
	@echo "  docker-logs    View service logs"
	@echo ""
	@echo "Services:"
	@echo "  mlflow-ui      Start MLflow UI"
	@echo "  airflow-webserver Start Airflow webserver"
	@echo "  api            Start FastAPI model server"
	@echo "  train          Run training pipeline"
	@echo ""
	@echo "Maintenance:"
	@echo "  clean          Clean build artifacts"
	@echo "  clean-data     Clean data directories"
	@echo "  clean-models   Clean model artifacts"

# ===========================================
# Setup
# ===========================================
install:
	pip install --upgrade pip
	pip install -e .

install-dev:
	pip install --upgrade pip
	pip install -e ".[dev]"
	pre-commit install

airflow-init:
	mkdir -p airflow/dags airflow/logs airflow/plugins
	docker compose -f docker/docker-compose.yml run --rm airflow-webserver airflow db init
	docker compose -f docker/docker-compose.yml run --rm airflow-webserver airflow users create \
		--username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com

# ===========================================
# Testing
# ===========================================
test:
	pytest -v

test-unit:
	pytest -v -m unit

test-integration:
	pytest -v -m integration

test-coverage:
	pytest --cov=src --cov-report=html --cov-report=term-missing

# ===========================================
# Code Quality
# ===========================================
lint:
	ruff check src/ tests/

lint-fix:
	ruff check --fix src/ tests/

format:
	black src/ tests/
	ruff check --fix src/ tests/

type-check:
	mypy src/

pre-commit:
	pre-commit run --all-files

# ===========================================
# Docker
# ===========================================
docker-build:
	docker compose -f docker/docker-compose.yml build

docker-up:
	docker compose -f docker/docker-compose.yml up -d

docker-down:
	docker compose -f docker/docker-compose.yml down

docker-down-v:
	docker compose -f docker/docker-compose.yml down -v

docker-logs:
	docker compose -f docker/docker-compose.yml logs -f

docker-ps:
	docker compose -f docker/docker-compose.yml ps

# ===========================================
# Services
# ===========================================
mlflow-ui:
	mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts

airflow-webserver:
	docker compose -f docker/docker-compose.yml up airflow-webserver

airflow-scheduler:
	docker compose -f docker/docker-compose.yml up airflow-scheduler

api:
	python -m src.serving.api

train:
	python -c "
	from src.data.ingestion import DataIngestion
	from src.models.trainer import ModelTrainer
	from src.config import load_config

	config = load_config('configs/config.yaml')
	ingestion = DataIngestion(config.data)
	X_train, X_test, y_train, y_test = ingestion.run_ingestion_pipeline('credit-g')

	trainer = ModelTrainer(config)
	results = trainer.train(X_train, y_train, X_test, y_test, run_name='manual_training')
	print(f'Training completed: {results[\"run_id\"]}')
	"

# ===========================================
# DVC
# ===========================================
dvc-init:
	dvc init
	dvc remote add -d myremote ${DVC_REMOTE_URL}

dvc-pull:
	dvc pull

dvc-push:
	dvc push

dvc-status:
	dvc status

# ===========================================
# Maintenance
# ===========================================
clean:
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .coverage htmlcov/
	rm -rf .mypy_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

clean-data:
	rm -rf data/raw/* data/processed/* data/external/*
	rm -rf mlruns/ mlartifacts/

clean-models:
	rm -rf models/

clean-all: clean clean-data clean-models
	rm -rf airflow/ logs/ reports/
	docker compose -f docker/docker-compose.yml down -v --remove-orphans

# ===========================================
# Utilities
# ===========================================
check-config:
	python -c "from src.config import load_config; c = load_config('configs/config.yaml'); print('Config loaded successfully')"

generate-data:
	python -c "
	from src.data.ingestion import DataIngestion
	from src.config import load_config
	config = load_config('configs/config.yaml')
	ingestion = DataIngestion(config.data)
	df = ingestion.fetch_sample_data('credit-g')
	print(f'Generated {len(df)} samples')
	"

# ===========================================
# CI/CD Helpers
# ===========================================
ci-test: lint type-check test

ci-build: docker-build

ci-deploy-staging:
	@echo "Deploying to staging..."
	# Add staging deployment commands

ci-deploy-production:
	@echo "Deploying to production..."
	# Add production deployment commands