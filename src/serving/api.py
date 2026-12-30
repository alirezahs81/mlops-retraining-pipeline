"""
FastAPI model serving application.
"""
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.config import get_settings

# Prometheus metrics
REQUEST_COUNT = Counter("mlops_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("mlops_request_latency_seconds", "Request latency", ["method", "endpoint"])
MODEL_VERSION = Gauge("mlops_model_version", "Current model version")
PREDICTION_COUNT = Counter("mlops_predictions_total", "Total predictions", ["model_version"])


# Global model state
model = None
feature_engineer = None
model_metadata: Dict[str, Any] = {}


class PredictionRequest(BaseModel):
    """Single prediction request."""
    features: Dict[str, Any] = Field(..., description="Feature dictionary")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    instances: List[Dict[str, Any]] = Field(..., description="List of feature dictionaries")


class PredictionResponse(BaseModel):
    """Single prediction response."""
    prediction: Any
    probability: Optional[float] = None
    model_version: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse]
    model_version: str
    total_latency_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_version: str
    model_loaded: bool
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    """Model info response."""
    model_name: str
    model_version: str
    model_type: str
    features: List[str]
    target_column: str
    metrics: Dict[str, float]
    loaded_at: str


start_time = time.time()


def _merge_disk_metadata(meta_path: Path, base: Dict[str, Any]) -> Dict[str, Any]:
    """Overlay models/metadata.json onto in-memory metadata if present."""
    if not meta_path.exists():
        return base
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            disk = json.load(f)
        merged = {**base, **disk}
        merged["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return merged
    except Exception as e:
        print(f"Warning: could not read metadata.json: {e}")
        return base


def load_model_artifacts() -> None:
    """Load model and feature engineer from disk.

    Supports:
    1. Combined payload produced by ModelTrainer
    2. Legacy separate files
    Always merges models/metadata.json when available.
    """
    global model, feature_engineer, model_metadata

    settings = get_settings()
    model_path = Path(settings.serving.model_path)
    models_dir = model_path.parent
    fe_path = models_dir / "feature_engineer.joblib"
    meta_path = models_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    loaded = joblib.load(model_path)

    if isinstance(loaded, dict) and "model" in loaded:
        model = loaded["model"]
        feature_engineer = loaded.get("feature_engineer")
        model_cfg = loaded.get("model_config") or {}
        if isinstance(model_cfg, dict):
            model_name = model_cfg.get("name", settings.model.name)
            model_version = model_cfg.get("version", settings.model.version)
        else:
            model_name = getattr(model_cfg, "name", settings.model.name)
            model_version = getattr(model_cfg, "version", settings.model.version)

        feature_names: List[str] = []
        if feature_engineer is not None and hasattr(feature_engineer, "get_feature_names"):
            try:
                feature_names = feature_engineer.get_feature_names()
            except Exception:
                feature_names = []

        model_metadata = {
            "model_name": model_name,
            "model_version": str(model_version),
            "run_id": loaded.get("run_id", "unknown"),
            "feature_names": feature_names,
            "target_column": settings.data.target_column,
            "metrics": {},
            "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    else:
        model = loaded
        from src.features.engineering import FeatureEngineer

        if fe_path.exists():
            fe_loaded = joblib.load(fe_path)
            if isinstance(fe_loaded, FeatureEngineer):
                feature_engineer = fe_loaded
            elif isinstance(fe_loaded, dict):
                feature_engineer = FeatureEngineer.load(str(fe_path))
            else:
                feature_engineer = fe_loaded
        else:
            feature_engineer = None

        model_metadata = {
            "model_name": settings.model.name,
            "model_version": str(settings.model.version),
            "run_id": "unknown",
            "feature_names": (
                feature_engineer.get_feature_names()
                if feature_engineer and hasattr(feature_engineer, "get_feature_names")
                else []
            ),
            "target_column": settings.data.target_column,
            "metrics": {},
            "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    model_metadata = _merge_disk_metadata(meta_path, model_metadata)

    raw_version = str(model_metadata.get("model_version", "0"))
    try:
        MODEL_VERSION.set(float(raw_version.replace(".", "")))
    except ValueError:
        MODEL_VERSION.set(0)

    print(
        f"Model loaded: {model_metadata.get('model_name')} "
        f"v{model_metadata.get('model_version')} "
        f"(type={type(model).__name__})"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_model_artifacts()
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")

    yield

    print("Shutting down...")


app = FastAPI(
    title="MLOps Model Serving API",
    description="Production-ready ML model serving with monitoring",
    version="0.1.0",
    lifespan=lifespan,
)

# Browser origins are explicitly allow-listed. Set CORS_ALLOW_ORIGINS as a
# comma-separated list when deploying a separate frontend.
cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()

    REQUEST_LATENCY.labels(
        method=request.method,
        endpoint=request.url.path,
    ).observe(duration)

    return response


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Liveness probe: the API process is responsive, even before a model is loaded."""
    return HealthResponse(
        status="healthy",
        model_version=model_metadata.get("model_version", "unknown"),
        model_loaded=model is not None,
        uptime_seconds=time.time() - start_time,
    )


@app.get("/ready", response_model=HealthResponse)
async def readiness_check():
    """Readiness probe: report unavailable until a model can serve predictions."""
    if model is None or feature_engineer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return HealthResponse(
        status="ready",
        model_version=model_metadata.get("model_version", "unknown"),
        model_loaded=True,
        uptime_seconds=time.time() - start_time,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfoResponse(
        model_name=model_metadata.get("model_name", "unknown"),
        model_version=model_metadata.get("model_version", "unknown"),
        model_type=type(model).__name__,
        features=model_metadata.get("feature_names", []),
        target_column=model_metadata.get("target_column", "target"),
        metrics=model_metadata.get("metrics", {}) or {},
        loaded_at=model_metadata.get("loaded_at", "unknown"),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if model is None or feature_engineer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()

    try:
        df = pd.DataFrame([request.features])
        X_transformed = feature_engineer.transform(df)
        prediction = model.predict(X_transformed)[0]

        probability = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_transformed)[0]
            probability = float(np.max(proba))

        if hasattr(feature_engineer, "inverse_transform_target"):
            prediction = feature_engineer.inverse_transform_target(np.array([prediction]))[0]

        latency_ms = (time.time() - start) * 1000

        PREDICTION_COUNT.labels(
            model_version=model_metadata.get("model_version", "unknown")
        ).inc()

        return PredictionResponse(
            prediction=prediction.item() if hasattr(prediction, "item") else prediction,
            probability=probability,
            model_version=model_metadata.get("model_version", "unknown"),
            latency_ms=latency_ms,
        )

    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    if model is None or feature_engineer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(request.instances) > 1000:
        raise HTTPException(status_code=400, detail="Batch size too large (max 1000)")

    start = time.time()

    try:
        df = pd.DataFrame(request.instances)
        X_transformed = feature_engineer.transform(df)
        predictions = model.predict(X_transformed)
        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_transformed)

        results = []
        for i, pred in enumerate(predictions):
            prob = None
            if probabilities is not None:
                prob = float(np.max(probabilities[i]))

            if hasattr(feature_engineer, "inverse_transform_target"):
                pred = feature_engineer.inverse_transform_target(np.array([pred]))[0]

            results.append(
                PredictionResponse(
                    prediction=pred.item() if hasattr(pred, "item") else pred,
                    probability=prob,
                    model_version=model_metadata.get("model_version", "unknown"),
                    latency_ms=0,
                )
            )

        total_latency_ms = (time.time() - start) * 1000

        PREDICTION_COUNT.labels(
            model_version=model_metadata.get("model_version", "unknown")
        ).inc(len(results))

        return BatchPredictionResponse(
            predictions=results,
            model_version=model_metadata.get("model_version", "unknown"),
            total_latency_ms=total_latency_ms,
        )

    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {exc}") from exc


@app.post("/model/reload")
async def reload_model():
    try:
        load_model_artifacts()
        return {"status": "success", "model_version": model_metadata.get("model_version")}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/")
async def root():
    return {
        "service": "MLOps Model Serving API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "readiness": "/ready",
        "model_info": "/model/info",
    }


if __name__ == "__main__":
    import uvicorn

    config = get_settings()
    uvicorn.run(
        "src.serving.api:app",
        host=config.serving.host,
        port=config.serving.port,
        workers=1,
    )
