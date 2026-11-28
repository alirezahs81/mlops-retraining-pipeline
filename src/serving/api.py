"""
FastAPI model serving application.
"""
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional
import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

from src.config import get_settings


# Prometheus metrics
REQUEST_COUNT = Counter("mlops_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("mlops_request_latency_seconds", "Request latency", ["method", "endpoint"])
MODEL_VERSION = Gauge("mlops_model_version", "Current model version")
PREDICTION_COUNT = Counter("mlops_predictions_total", "Total predictions", ["model_version"])


# Global model state
model = None
feature_engineer = None
model_metadata = {}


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


def load_model_artifacts() -> None:
    """Load model and feature engineer from disk."""
    global model, feature_engineer, model_metadata

    models_dir = Path("models")
    model_path = models_dir / "latest_model.joblib"
    fe_path = models_dir / "feature_engineer.joblib"
    meta_path = models_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = joblib.load(model_path)

    # Feature engineer is saved as a dict payload by FeatureEngineer.save();
    # wrap it back into a FeatureEngineer instance if needed.
    from src.features.engineering import FeatureEngineer

    fe_loaded = joblib.load(fe_path)
    if isinstance(fe_loaded, FeatureEngineer):
        feature_engineer = fe_loaded
    elif isinstance(fe_loaded, dict):
        feature_engineer = FeatureEngineer.load(str(fe_path))
    else:
        feature_engineer = fe_loaded

    if meta_path.exists():
        with open(meta_path, "r") as f:
            model_metadata = json.load(f)
    else:
        model_metadata = {
            "model_name": "unknown",
            "model_version": "unknown",
            "run_id": "unknown",
            "feature_names": feature_engineer.get_feature_names() if feature_engineer else [],
            "target_column": "target",
        }

    raw_version = str(model_metadata.get("model_version", "0"))
    try:
        MODEL_VERSION.set(float(raw_version.replace(".", "")))
    except ValueError:
        MODEL_VERSION.set(0)
    print(f"Model loaded: {model_metadata.get('model_name')} v{model_metadata.get('model_version')}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    try:
        load_model_artifacts()
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")

    yield

    # Shutdown
    print("Shutting down...")


app = FastAPI(
    title="MLOps Model Serving API",
    description="Production-ready ML model serving with monitoring",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Track request metrics."""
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
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_version=model_metadata.get("model_version", "unknown"),
        model_loaded=model is not None,
        uptime_seconds=time.time() - start_time,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return ModelInfoResponse(
        model_name=model_metadata.get("model_name", "unknown"),
        model_version=model_metadata.get("model_version", "unknown"),
        model_type=type(model).__name__,
        features=model_metadata.get("feature_names", []),
        target_column=model_metadata.get("target_column", "target"),
        metrics=model_metadata.get("metrics", {}),
        loaded_at=model_metadata.get("loaded_at", "unknown"),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make a single prediction."""
    if model is None or feature_engineer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()

    try:
        # Convert to DataFrame
        df = pd.DataFrame([request.features])

        # Transform features
        X_transformed = feature_engineer.transform(df)

        # Predict
        prediction = model.predict(X_transformed)[0]

        # Get probability if available
        probability = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_transformed)[0]
            probability = float(np.max(proba))

        # Inverse transform target if needed
        if hasattr(feature_engineer, "inverse_transform_target"):
            prediction = feature_engineer.inverse_transform_target(np.array([prediction]))[0]

        latency_ms = (time.time() - start) * 1000

        PREDICTION_COUNT.labels(model_version=model_metadata.get("model_version", "unknown")).inc()

        return PredictionResponse(
            prediction=prediction.item() if hasattr(prediction, "item") else prediction,
            probability=probability,
            model_version=model_metadata.get("model_version", "unknown"),
            latency_ms=latency_ms,
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Make batch predictions."""
    if model is None or feature_engineer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(request.instances) > 1000:
        raise HTTPException(status_code=400, detail="Batch size too large (max 1000)")

    start = time.time()

    try:
        # Convert to DataFrame
        df = pd.DataFrame(request.instances)

        # Transform features
        X_transformed = feature_engineer.transform(df)

        # Predict
        predictions = model.predict(X_transformed)
        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_transformed)

        # Format responses
        results = []
        for i, pred in enumerate(predictions):
            prob = None
            if probabilities is not None:
                prob = float(np.max(probabilities[i]))

            if hasattr(feature_engineer, "inverse_transform_target"):
                pred = feature_engineer.inverse_transform_target(np.array([pred]))[0]

            results.append(PredictionResponse(
                prediction=pred.item() if hasattr(pred, "item") else pred,
                probability=prob,
                model_version=model_metadata.get("model_version", "unknown"),
                latency_ms=0,  # Individual latency not tracked in batch
            ))

        total_latency_ms = (time.time() - start) * 1000

        PREDICTION_COUNT.labels(model_version=model_metadata.get("model_version", "unknown")).inc(len(results))

        return BatchPredictionResponse(
            predictions=results,
            model_version=model_metadata.get("model_version", "unknown"),
            total_latency_ms=total_latency_ms,
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {str(e)}")


@app.post("/model/reload")
async def reload_model():
    """Reload model from disk."""
    global model, feature_engineer, model_metadata

    try:
        load_model_artifacts()
        return {"status": "success", "model_version": model_metadata.get("model_version")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reload failed: {str(e)}")


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "MLOps Model Serving API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
        "model_info": "/model/info",
    }


if __name__ == "__main__":
    import uvicorn

    config = get_settings()
    uvicorn.run(
        "src.serving.api:app",
        host=config.serving.host,
        port=config.serving.port,
        workers=config.serving.workers,
    )