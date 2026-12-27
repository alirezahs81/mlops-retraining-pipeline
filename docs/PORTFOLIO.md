# Portfolio setup checklist

Use this once so the GitHub **About** box and README look interview-ready. The demo binds service ports to localhost and requires unique local credentials in `.env`.

## 1. Repository About (GitHub UI)

Open: https://github.com/alirezahs81/mlops-retraining-pipeline  
Click the gear next to **About**.

**Description** (paste):

```
End-to-end MLOps: train → track (MLflow) → retrain on drift → serve (FastAPI) → monitor (Prometheus/Grafana)
```

**Topics** (add one by one):

```
mlops
machine-learning
fastapi
mlflow
xgboost
docker
prometheus
grafana
airflow
python
model-serving
ci-cd
```

Optional checks:

- [x] Use README as homepage description
- [ ] Releases / packages if you publish tags later

## 2. Screenshots (recommended)

After running `scripts/demo.ps1` on Windows or `make demo` on Linux/macOS:

| Capture | URL | Save as |
|---------|-----|--------|
| FastAPI Swagger | http://localhost:8000/docs | `docs/images/api-docs.png` |
| Model info JSON | http://localhost:8000/model/info | `docs/images/model-info.png` |
| Grafana dashboard | http://localhost:3000 (credentials from the local `.env` file) → MLOps API Serving | `docs/images/grafana.png` |
| MLflow run | http://localhost:5000 | `docs/images/mlflow.png` |

Then in README, reference only screenshots captured from a successful local run (commit `docs/images/*`). Never commit `.env` or credentials.

```bash
mkdir -p docs/images
# save screenshots into docs/images/
git add docs/images
git commit -m "docs: add portfolio screenshots"
git push
```

## 3. Pin the repo on your profile

GitHub profile → **Customize your pins** → pin `mlops-retraining-pipeline`.

## 4. 60-second pitch

> Credit-risk classification packaged as production MLOps: config-driven training with MLflow, drift-triggered retrain path, FastAPI serving with hot reload, and Prometheus/Grafana. One command (`scripts/demo.ps1` on Windows or `make demo` on Linux/macOS) brings up the stack; CI validates tests, Compose configuration, and both serving/training image builds.

## 5. Design points to mention

1. Combined joblib payload (model + feature engineer)
2. `metadata.json` for `/model/info` without loading the model
3. Pipeline tasks independent of Airflow (`tasks.py` + `run_pipeline.py`)
4. Docker `serving` target without Airflow for fast CI
5. Deploy step calls `POST /model/reload`
