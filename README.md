# MLOps Automated Retraining Pipeline

[![CI](https://github.com/alirezahs81/mlops-retraining-pipeline/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/alirezahs81/mlops-retraining-pipeline/actions/workflows/ci-cd.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

End-to-end **MLOps** project: train a credit-risk model, track experiments, detect when to retrain, and **serve** predictions with monitoring — all runnable with one command.

> Built as a portfolio project to demonstrate production ML engineering practices, not only notebook training.

**Repo About text (for GitHub gear icon):**  
`End-to-end MLOps: train → track (MLflow) → retrain on drift → serve (FastAPI) → monitor (Prometheus/Grafana)`  
**Topics:** `mlops` · `fastapi` · `mlflow` · `xgboost` · `docker` · `prometheus` · `grafana` · `python`  
Full checklist: [docs/PORTFOLIO.md](docs/PORTFOLIO.md)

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

## Screenshots

After the PowerShell demo or `make demo`, capture these for the README (see [docs/PORTFOLIO.md](docs/PORTFOLIO.md)):

| What to show | URL |
|--------------|-----|
| OpenAPI / Swagger | http://localhost:8000/docs |
| Model metadata | http://localhost:8000/model/info |
| Grafana API dashboard | http://localhost:3000 (credentials configured in `.env`) |
| MLflow experiment | http://localhost:5000 |

Once saved under `docs/images/`, they render like:

```markdown
![API docs](docs/images/api-docs.png)
![Grafana](docs/images/grafana.png)
```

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

First, create a local environment file and replace the example credentials with unique values:

**Windows PowerShell**:

```powershell
Copy-Item .env.example .env
notepad .env
```

**Linux / macOS**:

```bash
cp .env.example .env
# Edit .env and set unique passwords before starting the stack.
```

**Windows PowerShell** (no Make/Git Bash required):

```powershell
.\scripts\demo.ps1
```

**Linux / macOS**:

```bash
make demo
```

The demo trains the OpenML `credit-g` model in the Python 3.10 training container, records the run in MLflow, reloads the API, and fails if the prediction smoke test fails.

**Local security defaults:** published service ports bind to `127.0.0.1`, and `.env` is git-ignored. Use unique credentials in `.env`; do not commit it. If a browser frontend runs on another origin, add that exact origin to `CORS_ALLOW_ORIGINS`.

| Service | URL |
|---------|-----|
| **API Swagger** | http://localhost:8000/docs |
| Health (liveness) | http://localhost:8000/health |
| Readiness (model loaded) | http://localhost:8000/ready |
| Model info | http://localhost:8000/model/info |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana (credentials from `.env`) | http://localhost:3000 |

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
├── configs/config.yaml
├── docker/                       # Dockerfile, compose, Grafana, Prometheus
├── docs/PORTFOLIO.md             # About text, topics, screenshot guide
├── scripts/smoke_api.sh
├── scripts/run_pipeline.py
├── src/
│   ├── data/  features/  models/
│   ├── monitoring/  pipeline/  serving/
├── tests/
├── Makefile
└── .github/workflows/ci-cd.yml
```

---

## API surface

| Method | Path | Purpose |
|--------|------|--------|
| GET | `/health` | Liveness probe; API process is responsive |
| GET | `/ready` | Readiness probe; returns 503 until model and preprocessor are loaded |
| GET | `/model/info` | Version, features, metrics |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch (≤1000) |
| POST | `/model/reload` | Reload artifacts from disk |
| GET | `/metrics` | Prometheus scrape |
| GET | `/docs` | OpenAPI UI |

```bash
make reload-api
make smoke
```

---

## Testing & CI

```bash
make test-unit
pytest tests/integration -v
```

GitHub Actions on `main` / `develop`: unit + integration tests, then build/push **`serving`** image to GHCR.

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

```bash
pip install -e ".[airflow]"   # only if you need Airflow locally
make docker-full
```

---

## Configuration

Primary file: [`configs/config.yaml`](configs/config.yaml)

- `model.hyperparameters` — XGBoost (`use_label_encoder` ignored if present)
- `mlflow.*` — tracking URI, experiment, registry name
- `serving.model_path` — default `models/latest_model.joblib`
- Env: `CONFIG_PATH`, `MLFLOW_TRACKING_URI`, `SERVING_BASE_URL`

---

## License

MIT — see [LICENSE](LICENSE).

## Author

Portfolio project by [alirezahs81](https://github.com/alirezahs81).
