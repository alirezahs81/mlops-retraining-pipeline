# Multi-stage Docker build for MLOps Retraining Pipeline
FROM python:3.10-slim AS base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set work directory
WORKDIR /app

# Copy dependency files and source (source is required for the editable install)
COPY pyproject.toml ./
COPY src/ ./src/

# Install Python dependencies.
# Airflow is installed first against its official constraints; its unpinned
# dependency tree otherwise makes pip's resolver fail with "resolution-too-deep".
RUN pip install --upgrade pip && \
    pip install "apache-airflow==2.10.5" \
        --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.10.txt" && \
    pip install -e .

# Development stage
FROM base AS development

# Install additional dev tools
RUN pip install -e ".[dev]"

# Copy source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY tests/ ./tests/
COPY .env.example .env

# Change ownership
RUN chown -R appuser:appuser /app

USER appuser

# Expose ports
EXPOSE 8000 9090

# Default command
CMD ["python", "-m", "src.serving.api"]


# Production stage
FROM base AS production

# Copy only necessary files
# (models/ is mounted at runtime by docker-compose; don't bake it into the image)
COPY src/ ./src/
COPY configs/ ./configs/

# Change ownership
RUN chown -R appuser:appuser /app

USER appuser

# Expose ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["python", "-m", "src.serving.api"]


# Airflow stage
FROM base AS airflow

# Install Airflow
# Airflow itself is already installed in the base stage (with its official
# constraints); only the Airflow home layout is prepared here.
ENV AIRFLOW_HOME=/app/airflow

# Copy Airflow config and DAGs
COPY src/pipeline/ ./src/pipeline/
COPY configs/ ./configs/

# Initialize Airflow
RUN mkdir -p $AIRFLOW_HOME/dags $AIRFLOW_HOME/logs $AIRFLOW_HOME/plugins && \
    chown -R appuser:appuser $AIRFLOW_HOME

USER appuser

# Expose Airflow ports
EXPOSE 8080

# Default command (override in docker-compose)
CMD ["airflow", "standalone"]


# Training stage (for running training jobs)
FROM base AS training

COPY src/ ./src/
COPY configs/ ./configs/
COPY data/ ./data/
COPY notebooks/ ./notebooks/

RUN chown -R appuser:appuser /app

USER appuser

CMD ["python", "-m", "src.pipeline.dag"]