"""Regression tests for API liveness and model readiness semantics."""

from fastapi.testclient import TestClient

import src.serving.api as api


def test_health_is_liveness_even_before_model_load(monkeypatch):
    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr(api, "feature_engineer", None)
    monkeypatch.setattr(api, "model_metadata", {})

    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is False


def test_ready_returns_service_unavailable_without_model(monkeypatch):
    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr(api, "feature_engineer", None)

    response = TestClient(api.app).get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model not loaded"


def test_ready_succeeds_when_model_and_preprocessor_are_loaded(monkeypatch):
    monkeypatch.setattr(api, "model", object())
    monkeypatch.setattr(api, "feature_engineer", object())
    monkeypatch.setattr(api, "model_metadata", {"model_version": "1.0.0"})

    response = TestClient(api.app).get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_version"] == "1.0.0"
