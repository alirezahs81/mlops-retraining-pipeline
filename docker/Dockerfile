# Multi-stage Docker build for MLOps Retraining Pipeline
FROM python:3.10-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

COPY pyproject.toml ./
COPY README.md ./
COPY src/ ./src/

# ---------------------------------------------------------------------------
# Serving stage: lean image for FastAPI only (no Airflow)
# ---------------------------------------------------------------------------
FROM base AS serving

# Install only what the API needs (avoid Airflow resolution cost)
RUN pip install --upgrade pip && \
    pip install \
      "scikit-learn>=1.3.0" \
      "xgboost>=2.0.0" \
      "pandas>=2.0.0,<3" \
      "numpy>=1.24.0,<3" \
      "mlflow>=2.8.0,<3" \
      "fastapi>=0.104.0" \
      "uvicorn[standard]>=0.24.0" \
      "pydantic>=2.5.0" \
      "pydantic-settings>=2.1.0" \
      "prometheus-client>=0.19.0" \
      "pyyaml>=6.0.1" \
      "joblib>=1.3.0" \
      "python-dotenv>=1.0.0" \
      "matplotlib>=3.7.0" \
      "requests>=2.31.0"

COPY src/ ./src/
COPY configs/ ./configs/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]


# ---------------------------------------------------------------------------
# Full base with project install (includes Airflow constraints path)
# ---------------------------------------------------------------------------
FROM base AS full-base

RUN pip install --upgrade pip && \
    pip install "apache-airflow==2.10.5" \
        --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.10.txt" && \
    pip install -e .


# Development stage
FROM full-base AS development

RUN pip install -e ".[dev]"

COPY src/ ./src/
COPY configs/ ./configs/
COPY tests/ ./tests/
COPY .env.example .env

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 9090
CMD ["python", "-m", "src.serving.api"]


# Production stage (full deps — prefer `serving` for API-only)
FROM full-base AS production

COPY src/ ./src/
COPY configs/ ./configs/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 9090

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]


# Airflow stage
FROM full-base AS airflow

ENV AIRFLOW_HOME=/app/airflow

COPY src/pipeline/ ./src/pipeline/
COPY configs/ ./configs/

RUN mkdir -p $AIRFLOW_HOME/dags $AIRFLOW_HOME/logs $AIRFLOW_HOME/plugins && \
    chown -R appuser:appuser $AIRFLOW_HOME

USER appuser

EXPOSE 8080
CMD ["airflow", "standalone"]


# Training stage: core ML dependencies only (no Airflow installation).
# This keeps the portfolio demo reproducible on Python 3.10 in Docker,
# independently of the Python version installed on the host.
FROM base AS training

RUN pip install --upgrade pip && pip install .

COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

RUN mkdir -p /app/models /app/data/raw /app/data/processed && \
    chown -R appuser:appuser /app

USER appuser

CMD ["python", "scripts/train_demo.py"]
