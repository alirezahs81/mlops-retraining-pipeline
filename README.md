# MLOps Automated Retraining Pipeline

A production-ready MLOps pipeline for automated model retraining with drift detection, performance monitoring, and continuous deployment.

## 🏗️ Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Data      │────▶│  Validate   │────▶│   Drift     │────▶│  Performance│
│  Ingestion  │     │   Data      │     │  Detection  │     │  Monitor    │
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
                           │                    │                    │
                           ▼                    ▼                    ▼
                    ┌─────────────────────────────────────────────────────┐
                    │              Retraining Decision                    │
                    │  (Drift OR Performance Drop OR Manual Trigger)      │
                    └─────────────────────────────────────────────────────┘
                                         │
                    ┌────────────────────┼────────────────────┐
                    ▼                    ▼                    ▼
           ┌─────────────┐      ┌─────────────┐      ┌─────────────┐
           │   Train     │      │  Evaluate   │      │  Register   │
           │   Model     │      │  Model      │      │  Model      │
           └─────────────┘      └─────────────┘      └─────────────┘
                    │                    │                    │
                    ▼                    ▼                    ▼
           ┌─────────────────────────────────────────────────────┐
           │              Deploy to Serving                      │
           │         (FastAPI + Docker + K8s)                    │
           └─────────────────────────────────────────────────────┘
```

## 🚀 Features

- **Automated Retraining**: Triggered by data drift, performance degradation, or schedule
- **Data Drift Detection**: Using Evidently AI for statistical drift detection
- **Performance Monitoring**: Tracks model metrics over time with degradation alerts
- **Experiment Tracking**: MLflow integration for reproducible experiments
- **Model Registry**: Versioned models with stage transitions (Staging → Production)
- **Model Serving**: FastAPI with Prometheus metrics
- **Orchestration**: Apache Airflow DAGs for pipeline scheduling
- **CI/CD**: GitHub Actions for automated testing and deployment
- **Monitoring**: Prometheus + Grafana dashboards

## 📦 Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- Git

### Installation

```bash
# Clone repository
git clone <repo-url>
cd mlops-retraining-pipeline

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

### Configuration

Copy and modify the configuration:

```bash
cp .env.example .env
# Edit .env with your settings
```

### Run with Docker Compose

```bash
# Start all services
docker-compose -f docker/docker-compose.yml up -d

# Access services:
# - MLflow UI: http://localhost:5000
# - Model API: http://localhost:8000/docs
# - Airflow UI: http://localhost:8081
# - Grafana: http://localhost:3000 (admin/admin)
# - Prometheus: http://localhost:9090
```

### Run Locally (Development)

```bash
# Start MLflow
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db

# Run training pipeline
python -m src.pipeline.dag

# Start API server
python -m src.serving.api
```

## 📁 Project Structure

```
mlops-retraining-pipeline/
├── configs/                 # Configuration files
│   └── config.yaml         # Main configuration
├── data/                   # Data directories (DVC tracked)
│   ├── raw/               # Raw data
│   ├── processed/         # Processed data
│   └── external/          # External data sources
├── docker/                 # Docker files
│   ├── Dockerfile         # Multi-stage build
│   ├── docker-compose.yml # Service orchestration
│   ├── prometheus.yml     # Prometheus config
│   └── grafana/           # Grafana dashboards & datasources
├── notebooks/              # Jupyter notebooks for exploration
├── src/                    # Source code
│   ├── config.py          # Configuration loader
│   ├── data/              # Data ingestion & validation
│   ├── features/          # Feature engineering
│   ├── models/            # Training, evaluation, registry
│   ├── monitoring/        # Drift detection & performance monitoring
│   ├── pipeline/          # Airflow DAGs
│   └── serving/           # FastAPI model serving
├── tests/                  # Test suite
│   ├── unit/             # Unit tests
│   └── integration/      # Integration tests
├── .github/workflows/      # CI/CD pipelines
├── pyproject.toml          # Project configuration
└── README.md
```

## ⚙️ Configuration

Key configuration options in `configs/config.yaml`:

```yaml
# Retraining triggers
retraining:
  triggers:
    - type: "schedule"
      config:
        cron: "0 2 * * *"  # Daily at 2 AM
    - type: "data_drift"
      config:
        threshold: 0.3
    - type: "performance_drop"
      config:
        metric: "f1"
        threshold: 0.05

# Drift detection
evidently:
  drift_share_threshold: 0.5

# Model serving
serving:
  host: "0.0.0.0"
  port: 8000
```

## 🔄 Pipeline Triggers

The pipeline supports multiple retraining triggers:

| Trigger | Description | Configuration |
|---------|-------------|---------------|
| **Schedule** | Cron-based scheduled retraining | `cron: "0 2 * * *"` |
| **Data Drift** | Statistical drift detection | `threshold: 0.3` |
| **Performance Drop** | Metric degradation monitoring | `metric: "f1", threshold: 0.05` |
| **Manual** | API/CLI triggered | `manual_trigger: true` |

## 📊 Monitoring

### Prometheus Metrics

- `mlops_requests_total` - Request count by endpoint/status
- `mlops_request_latency_seconds` - Request latency histogram
- `mlops_predictions_total` - Prediction count by model version
- `mlops_model_version` - Current model version

### Grafana Dashboards

Pre-built dashboards for:
- API performance (latency, throughput, errors)
- Model predictions rate
- Model version tracking
- System health

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test types
pytest -m unit        # Unit tests only
pytest -m integration # Integration tests only
pytest -m "not slow"  # Skip slow tests
```

## 🚢 Deployment

### Docker Image

```bash
# Build
docker build -f docker/Dockerfile -t mlops-api:latest --target production .

# Run
docker run -p 8000:8000 mlops-api:latest
```

### Kubernetes

```bash
# Apply manifests (create your own k8s/ directory)
kubectl apply -f k8s/
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MLFLOW_TRACKING_URI` | MLflow server URI | `sqlite:///mlflow.db` |
| `CONFIG_PATH` | Config file path | `configs/config.yaml` |
| `LOG_LEVEL` | Logging level | `INFO` |

## 🔧 Development

### Code Quality

```bash
# Format code
black src/ tests/
ruff check --fix src/ tests/

# Type check
mypy src/

# Run pre-commit
pre-commit run --all-files
```

### Adding New Features

1. Create feature branch
2. Add tests
3. Implement feature
4. Update documentation
5. Submit PR

## 📚 API Reference

### Model Serving Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/model/info` | GET | Model metadata |
| `/predict` | POST | Single prediction |
| `/predict/batch` | POST | Batch predictions |
| `/model/reload` | POST | Reload model from disk |
| `/metrics` | GET | Prometheus metrics |

### Example Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "feature_1": 0.5,
      "feature_2": 5.2,
      "feature_3": "A",
      "feature_4": "X",
      "feature_5": 1.2
    }
  }'
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- [MLflow](https://mlflow.org/) for experiment tracking
- [Evidently AI](https://evidentlyai.com/) for drift detection
- [Apache Airflow](https://airflow.apache.org/) for orchestration
- [FastAPI](https://fastapi.tiangolo.com/) for model serving