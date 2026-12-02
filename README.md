# MLOps Automated Retraining Pipeline

Production-oriented pipeline for **train → evaluate → register → serve**, with optional drift/performance triggers, MLflow tracking, and a lightweight Docker core stack.

## Architecture

```
Data Ingestion → Validation → Feature Engineering → Train / CV
        → Evaluate → metadata.json + joblib → Model Registry (MLflow)
        → FastAPI Serving (/predict) → Prometheus metrics
```

Optional path: drift / performance monitors → Airflow DAG → retrain.

## Features

- **Training**: XGBoost + sklearn pipelines, cross-validation, MLflow logging
- **Artifacts**: combined `models/latest_model.joblib` + rich `models/metadata.json`
- **Serving**: FastAPI (`/predict`, `/predict/batch`, `/model/info`, `/metrics`)
- **Tests**: unit tests + API integration tests (`tests/integration/test_api.py`)
- **Docker**: lean `serving` image; Compose profiles `core` / `full` / `production`
- **CI**: GitHub Actions — lint, unit, integration, push `serving` image

## Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose (for the stack demo)
- Git

### Install (local)

```bash
git clone https://github.com/alirezahs81/mlops-retraining-pipeline.git
cd mlops-retraining-pipeline

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e ".[dev]"
```

### Fastest path: train + core Docker stack

```bash
# Trains on OpenML credit-g, writes models/, then starts API + MLflow + Prometheus + Grafana
make demo

# Smoke-test the API
bash scripts/smoke_api.sh
```

Services after `make demo` / `make docker-core`:

| Service    | URL |
|-----------|-----|
| API docs  | http://localhost:8000/docs |
| Health    | http://localhost:8000/health |
| MLflow    | http://localhost:5000 |
| Prometheus| http://localhost:9090 |
| Grafana   | http://localhost:3000 (admin / admin) |

### Local train & serve (no Docker)

```bash
make train          # → models/latest_model.joblib + models/metadata.json
make api            # uvicorn on :8000
bash scripts/smoke_api.sh
```

### Docker profiles

```bash
make docker-core    # api + mlflow + prometheus + grafana
make docker-full    # core + Airflow
make docker-down
```

Build target used by CI and core stack: **`serving`** (no Airflow in the image).

## Project structure

```
mlops-retraining-pipeline/
├── configs/config.yaml
├── docker/
│   ├── Dockerfile              # targets: serving | production | airflow | training
│   ├── docker-compose.yml      # profiles: core | full | production
│   └── prometheus.yml
├── models/                     # latest_model.joblib, metadata.json (runtime)
├── scripts/
│   └── smoke_api.sh            # health + predict smoke test
├── src/
│   ├── config.py
│   ├── data/                   # ingestion, validation
│   ├── features/               # FeatureEngineer
│   ├── models/                 # trainer, evaluator, registry
│   ├── monitoring/             # drift + performance
│   ├── pipeline/               # Airflow DAG
│   └── serving/api.py          # FastAPI app
├── tests/
│   ├── unit/
│   └── integration/            # pipeline + API TestClient tests
├── Makefile
└── .github/workflows/ci-cd.yml
```

## Model artifacts

After `make train`:

| File | Purpose |
|------|--------|
| `models/latest_model.joblib` | `{model, feature_engineer, run_id, model_config}` for serving |
| `models/metadata.json` | metrics, feature names, class labels, timestamps for `/model/info` |

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness + model loaded |
| `/model/info` | GET | Name, version, features, metrics |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Up to 1000 instances |
| `/model/reload` | POST | Reload joblib + metadata from disk |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | OpenAPI UI |

Example (credit-g style features after training on that dataset):

```bash
bash scripts/smoke_api.sh http://localhost:8000
```

Or with curl:

```bash
curl -s http://localhost:8000/health | jq
curl -s -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @- <<'EOF'
{"features": {
  "checking_status": "0<=X<200",
  "duration": 18,
  "credit_history": "delayed previously",
  "purpose": "business",
  "credit_amount": 2427,
  "savings_status": "<100",
  "employment": "1<=X<4",
  "installment_commitment": 4,
  "personal_status": "male single",
  "other_parties": "none",
  "residence_since": 2,
  "property_magnitude": "car",
  "age": 35,
  "other_payment_plans": "none",
  "housing": "own",
  "existing_credits": 1,
  "job": "skilled",
  "num_dependents": 1,
  "own_telephone": "yes",
  "foreign_worker": "yes"
}}
EOF
```

## Testing

```bash
make test-unit
pytest tests/integration -v          # includes API integration tests
pytest --cov=src --cov-report=term-missing
```

CI runs unit tests, integration tests, then builds/pushes the **serving** image.

## Configuration

Main file: `configs/config.yaml`

- `model.hyperparameters` — XGBoost params (`use_label_encoder` is ignored if present)
- `mlflow.*` — tracking URI, experiment, registered model name
- `serving.model_path` — default `models/latest_model.joblib`
- `retraining.triggers` — schedule / data_drift / performance_drop

Environment overrides:

| Variable | Description |
|----------|-------------|
| `CONFIG_PATH` | Path to YAML config |
| `MLFLOW_TRACKING_URI` | MLflow tracking server |

## Makefile targets

| Target | Action |
|--------|--------|
| `make train` | Local train → `models/` |
| `make api` | Local uvicorn |
| `make demo` | train + docker-core + wait for health |
| `make docker-core` | Core Compose profile |
| `make docker-full` | Core + Airflow |
| `make test-unit` | Unit tests |

## License

MIT — see `LICENSE` if present.

## Acknowledgments

MLflow, Evidently, Apache Airflow, FastAPI, scikit-learn, XGBoost.
