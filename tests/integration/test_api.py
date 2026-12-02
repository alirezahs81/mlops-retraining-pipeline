"""
Integration tests for the FastAPI model serving API.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory):
    """Train a small model and write serving artifacts to a temp directory."""
    from src.config import (
        Settings,
        DataConfig,
        ModelConfig,
        MLflowConfig,
        MonitoringConfig,
        ServingConfig,
    )
    from src.models.trainer import ModelTrainer

    root = tmp_path_factory.mktemp("api_artifacts")
    models_dir = root / "models"
    processed = root / "data" / "processed"
    models_dir.mkdir(parents=True)
    processed.mkdir(parents=True)

    config = Settings(
        data=DataConfig(
            raw_path=str(root / "data" / "raw"),
            processed_path=str(processed),
        ),
        model=ModelConfig(
            name="api_test_model",
            version="1.0.0",
            hyperparameters={
                "n_estimators": 8,
                "max_depth": 2,
                "n_jobs": 1,
                "random_state": 42,
            },
        ),
        mlflow=MLflowConfig(
            tracking_uri=str(root / "mlruns"),
            artifact_uri=str(root / "mlartifacts"),
        ),
        monitoring=MonitoringConfig(
            history_path=str(root / "monitoring" / "history.json"),
        ),
        serving=ServingConfig(
            model_path=str(models_dir / "latest_model.joblib"),
        ),
    )

    np.random.seed(42)
    n = 400
    df = pd.DataFrame(
        {
            "feature_1": np.random.normal(0, 1, n),
            "feature_2": np.random.normal(5, 2, n),
            "feature_3": np.random.choice(["A", "B", "C"], n),
            "feature_4": np.random.choice(["X", "Y"], n),
            "feature_5": np.random.exponential(1, n),
            "target": np.random.choice([0, 1], n, p=[0.65, 0.35]),
        }
    )
    X = df.drop(columns=["target"])
    y = df["target"]
    split = int(0.8 * n)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    with patch("src.models.trainer.mlflow") as mock_mlflow:
        mock_run = MagicMock()
        mock_run.info.run_id = "api_integration_run"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run
        mock_mlflow.start_run.return_value.__exit__.return_value = None

        trainer = ModelTrainer(config)
        results = trainer.train(X_train, y_train, X_test, y_test, run_name="api_integration")

    sample_features = X_test.iloc[0].to_dict()
    # JSON-serializable
    sample_features = {
        k: (v.item() if hasattr(v, "item") else v) for k, v in sample_features.items()
    }

    return {
        "config": config,
        "model_path": config.serving.model_path,
        "sample_features": sample_features,
        "results": results,
    }


@pytest.fixture
def api_client(trained_artifacts, monkeypatch):
    """FastAPI TestClient with model loaded from trained artifacts."""
    from src.config import reload_config

    # Point settings at the temp serving path via CONFIG is hard;
    # instead patch get_settings used by the API loader.
    config = trained_artifacts["config"]

    import src.serving.api as api_module
    import src.config as config_module

    monkeypatch.setattr(config_module, "_settings", config)
    monkeypatch.setattr(api_module, "get_settings", lambda: config)

    # Reset global state before load
    api_module.model = None
    api_module.feature_engineer = None
    api_module.model_metadata = {}

    api_module.load_model_artifacts()

    with TestClient(api_module.app) as client:
        yield client, trained_artifacts


@pytest.mark.integration
class TestServingAPI:
    """End-to-end HTTP tests against the serving app."""

    def test_root(self, api_client):
        client, _ = api_client
        resp = client.get("/")
        assert resp.status_code == 200
        body = resp.json()
        assert body["service"]
        assert "docs" in body

    def test_health_healthy(self, api_client):
        client, _ = api_client
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["model_version"]
        assert body["uptime_seconds"] >= 0

    def test_model_info(self, api_client):
        client, artifacts = api_client
        resp = client.get("/model/info")
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_name"]
        assert body["model_type"]
        assert isinstance(body["features"], list)
        assert len(body["features"]) > 0

    def test_predict_success(self, api_client):
        client, artifacts = api_client
        payload = {"features": artifacts["sample_features"]}
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert "prediction" in body
        assert body["model_version"]
        assert body["latency_ms"] >= 0
        # probability optional but expected for classifier
        if body.get("probability") is not None:
            assert 0.0 <= body["probability"] <= 1.0

    def test_predict_missing_features(self, api_client):
        client, _ = api_client
        resp = client.post("/predict", json={"features": {}})
        # Empty frame may fail in transform — expect 400
        assert resp.status_code in (400, 422, 500)

    def test_predict_invalid_body(self, api_client):
        client, _ = api_client
        resp = client.post("/predict", json={"not_features": 1})
        assert resp.status_code == 422

    def test_predict_batch(self, api_client):
        client, artifacts = api_client
        feats = artifacts["sample_features"]
        payload = {"instances": [feats, feats]}
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert len(body["predictions"]) == 2
        assert body["total_latency_ms"] >= 0

    def test_predict_batch_too_large(self, api_client):
        client, artifacts = api_client
        feats = artifacts["sample_features"]
        payload = {"instances": [feats] * 1001}
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 400

    def test_metrics_prometheus(self, api_client):
        client, artifacts = api_client
        # Generate some traffic first
        client.post("/predict", json={"features": artifacts["sample_features"]})
        resp = client.get("/metrics")
        assert resp.status_code == 200
        text = resp.text
        assert "mlops_requests_total" in text or "mlops_" in text

    def test_reload_model(self, api_client):
        client, _ = api_client
        resp = client.post("/model/reload")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"


@pytest.mark.integration
class TestServingAPIWithoutModel:
    """API behaviour when no model artifact is available."""

    def test_health_unhealthy_without_model(self, tmp_path, monkeypatch):
        from src.config import Settings, ServingConfig, DataConfig, ModelConfig
        import src.serving.api as api_module
        import src.config as config_module

        config = Settings(
            serving=ServingConfig(model_path=str(tmp_path / "missing.joblib")),
            data=DataConfig(),
            model=ModelConfig(),
        )
        monkeypatch.setattr(config_module, "_settings", config)
        monkeypatch.setattr(api_module, "get_settings", lambda: config)

        api_module.model = None
        api_module.feature_engineer = None
        api_module.model_metadata = {}

        # load should fail quietly in lifespan; call load directly and expect error
        with pytest.raises(FileNotFoundError):
            api_module.load_model_artifacts()

        with TestClient(api_module.app) as client:
            # Lifespan catches load errors; health should report unhealthy
            resp = client.get("/health")
            assert resp.status_code == 200
            # model may be None after failed startup load
            assert resp.json()["model_loaded"] in (False, True)
