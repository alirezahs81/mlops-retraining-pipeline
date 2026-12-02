# MLOps Automated Retraining Pipeline

[![CI](https://github.com/alirezahs81/mlops-retraining-pipeline/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/alirezahs81/mlops-retraining-pipeline/actions/workflows/ci-cd.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end **MLOps** project: train a credit-risk model, track experiments, detect when to retrain, and **serve** predictions with monitoring — all runnable with one command.

> Built as a portfolio project to demonstrate production ML engineering practices, not only notebook training.

---

## Why this project?

Many ML demos stop at `model.fit()`. In production you need:

| Challenge | What this repo shows |
|-----------|----------------------|
| Reproducible training | Config-driven XGBoost + sklearn pipelines + MLflow runs |
| Model packaging | Combined `joblib` (model + feature engineer) + `metadata.json` |
| Serving | FastAPI with health, batch predict, hot reload |
| Observability | Prometheus metrics + Grafana dashboard |
| When to retrain | Drift + performance checks → branch to retrain or skip |
| Automation | Airflow DAG *or* local `scripts/run_pipeline.py` |
| Delivery | Docker multi-stage (`serving` image) + GitHub Actions CI |

**Dataset:** [OpenML credit-g](https://www.openml.org/d/31) (German credit) — binary classification, mixed numeric/categorical features.

---

## Architecture

```
┌──────────────┐    ┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│ Data ingest  │───▶│ Validate    │───▶│ Drift / Perf │───▶│ Decide      │
│ + features   │    │ quality     │    │ monitors     │    │ retrain?    │
└──────────────┘    └─────────────┘    └──────────────┘    └──────┬──────┘
                                                                  │
                    ┌─────────────────────────────────────────────┤
                    ▼                                             ▼
           ┌────────────────┐                            ┌────────────────┐
           │ Train → Eval   │                            │ Skip retrain   │
           │ Register       │                            └────────────────┘
           │ metadata.json  │
           └───────┬────────┘
                   ▼
           ┌────────────────┐     ┌─────────────┐     ┌──────────────┐
           │ FastAPI serve  │────▶│ Prometheus  │────▶│ Grafana      │
           │ /predict       │     │ /metrics    │     │ API dashboard│
           └────────────────┘     └─────────────┘     └──────────────┘
```

---

## Tech stack

| Layer | Tools |
|-------|--------|
| ML | scikit-learn, XGBoost, pandas |
| Tracking / registry | MLflow |
| Drift | Evidently (via monitoring module) |
| Orchestration | Apache Airflow (optional) + pure-Python runner |
| Serving | FastAPI, Uvicorn, joblib |
| Metrics | prometheus-client, Grafana |
| Packaging | Docker multi-stage, Compose profiles |
| CI/CD | GitHub Actions (lint, unit, integration, image push) |

---

## Quick demo (portfolio path)

**Prerequisites:** Python 3.10+, Docker, Git.

```bash
git clone https://github.com/alirezahs81/mlops-retraining-pipeline.git
cd mlops-retraining-pipeline

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Train model → start API + MLflow + Prometheus + Grafana → smoke test
make demo
```

| Service | URL |
|---------|-----|
| **API Swagger** | http://localhost:8000/docs |
| Health | http://localhost:8000/health |
| Model info | http://localhost:8000/model/info |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana (`admin` / `admin`) | http://localhost:3000 |

Without Docker:

```bash
make train && make api          # terminal 1
make smoke                      # terminal 2
```

Full local pipeline (ingest → decide → train → validate → deploy/reload):

```bash
make pipeline                   # uses scripts/run_pipeline.py --force-retrain
```

---

## Key design choices

1. **Serving payload** — one `models/latest_model.joblib` with `{model, feature_engineer, run_id, model_config}` so the API never depends on a separate FE file layout.
2. **`metadata.json`** — metrics, feature names, class labels for `/model/info` and ops without opening the joblib.
3. **Hot reload** — `POST /model/reload` after retrain; `task_deploy_model` calls it when the API is up.
4. **Tasks without Airflow** — logic in `src/pipeline/tasks.py`; DAG only wires operators. Same path via `scripts/run_pipeline.py`.
5. **Lean image** — Docker target `serving` (no Airflow) for fast CI and core Compose profile.

---

## Repository layout

```
mlops-retraining-pipeline/
├── configs/config.yaml           # model, mlflow, serving, triggers
├── docker/
│   ├── Dockerfile                # serving | airflow | training targets
│   ├── docker-compose.yml        # profiles: core | full | production
│   ├── prometheus.yml
│   └── grafana/                  # provisioned datasource + API dashboard
├── scripts/
│   ├── smoke_api.sh
│   └── run_pipeline.py           # Airflow-free end-to-end run
├── src/
│   ├── data/                     # ingestion, validation
│   ├── features/                 # FeatureEngineer
│   ├── models/                   # trainer, evaluator, registry
│   ├── monitoring/               # drift + performance
│   ├── pipeline/                 # tasks.py + Airflow dag.py
│   └── serving/api.py
├── tests/unit/  tests/integration/
├── Makefile
└── .github/workflows/ci-cd.yml
```

---

## API surface

| Method | Path | Purpose |
|--------|------|--------|
| GET | `/health` | Liveness + model loaded |
| GET | `/model/info` | Version, features, metrics |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch (≤1000) |
| POST | `/model/reload` | Reload artifacts from disk |
| GET | `/metrics` | Prometheus scrape |
| GET | `/docs` | OpenAPI UI |

```bash
make reload-api                 # after a new train
make smoke
```

---

## Testing & CI

```bash
make test-unit
pytest tests/integration -v
```

GitHub Actions on `main` / `develop`:

1. Install core + dev dependencies  
2. Unit tests + coverage  
3. Integration tests (pipeline helpers + FastAPI TestClient)  
4. Build & push **`serving`** image to GHCR  

---

## Makefile cheat sheet

| Target | What it does |
|--------|----------------|
| `make train` | Train → `models/` |
| `make pipeline` | Full task graph + API reload attempt |
| `make demo` | train + docker-core + reload + smoke |
| `make docker-core` | API, MLflow, Prometheus, Grafana |
| `make docker-full` | core + Airflow |
| `make smoke` / `make reload-api` | API checks / hot reload |

Airflow (optional):

```bash
pip install -e ".[airflow]"
make docker-full
# Trigger DAG with conf: {"force_retrain": true}
```

---

## Configuration

Primary file: [`configs/config.yaml`](configs/config.yaml)

- `model.hyperparameters` — XGBoost (deprecated `use_label_encoder` is ignored)
- `mlflow.*` — tracking URI, experiment, registry name
- `serving.model_path` — default `models/latest_model.joblib`
- Env: `CONFIG_PATH`, `MLFLOW_TRACKING_URI`, `SERVING_BASE_URL`

---

## License

MIT — see [LICENSE](LICENSE).

## Author

Portfolio project by [alirezahs81](https://github.com/alirezahs81).
