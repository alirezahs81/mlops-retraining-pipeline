"""
Unit tests for models module.
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.models.registry import ModelRegistry


class TestModelTrainer:
    """Tests for ModelTrainer class."""

    def test_init(self, mock_config):
        """Test initialization."""
        trainer = ModelTrainer(mock_config)
        assert trainer.config == mock_config
        assert trainer.model is None
        assert trainer.run_id is None

    def test_get_model(self, mock_config):
        """Test model initialization."""
        trainer = ModelTrainer(mock_config)
        model = trainer.get_model()

        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

    @patch("src.models.trainer.mlflow")
    def test_train_basic(self, mock_mlflow, sample_data, mock_config):
        """Test basic training flow."""
        # Mock MLflow
        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        trainer = ModelTrainer(mock_config)
        X_train = sample_data.drop(columns=["target"]).iloc[:800]
        y_train = sample_data["target"].iloc[:800]
        X_test = sample_data.drop(columns=["target"]).iloc[800:]
        y_test = sample_data["target"].iloc[800:]

        results = trainer.train(X_train, y_train, X_test, y_test, run_name="test")

        assert "model" in results
        assert "feature_engineer" in results
        assert "run_id" in results
        assert "train_metrics" in results
        assert "val_metrics" in results
        assert "cv_metrics" in results

        # Check metrics exist
        assert "train_accuracy" in results["train_metrics"]
        assert "val_accuracy" in results["val_metrics"]

    @patch("src.models.trainer.mlflow")
    def test_cross_validate(self, mock_mlflow, sample_data, mock_config):
        """Test cross-validation."""
        mock_run = MagicMock()
        mock_run.info.run_id = "test_run_id"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        trainer = ModelTrainer(mock_config)
        X_train = sample_data.drop(columns=["target"]).iloc[:800]
        y_train = sample_data["target"].iloc[:800]

        fe = trainer.feature_engineer
        X_transformed = fe.fit_transform(X_train, y_train)
        y_transformed = fe.transform_target(y_train)

        cv_results = trainer._cross_validate(X_transformed, y_transformed)

        assert "accuracy_mean" in cv_results
        assert "accuracy_std" in cv_results
        assert "f1_mean" in cv_results
        assert cv_results["accuracy_mean"] >= 0
        assert cv_results["accuracy_mean"] <= 1


class TestModelEvaluator:
    """Tests for ModelEvaluator class."""

    def test_init(self, mock_config):
        """Test initialization."""
        evaluator = ModelEvaluator(mock_config)
        assert evaluator.config == mock_config

    def test_calculate_metrics(self, mock_config):
        """Test metric calculation."""
        evaluator = ModelEvaluator(mock_config)

        y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 1, 0, 0, 1, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.3, 0.7, 0.6])

        metrics = evaluator._calculate_metrics(y_true, y_pred, y_proba, "test")

        assert "test_accuracy" in metrics
        assert "test_f1_weighted" in metrics
        assert "test_roc_auc" in metrics
        assert 0 <= metrics["test_accuracy"] <= 1

    def test_calculate_metrics_no_proba(self, mock_config):
        """Test metric calculation without probabilities."""
        evaluator = ModelEvaluator(mock_config)

        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 0])

        metrics = evaluator._calculate_metrics(y_true, y_pred, None, "test")

        assert "test_accuracy" in metrics
        assert "test_roc_auc" not in metrics

    @patch("src.models.evaluator.plt")
    def test_create_visualizations(self, mock_plt, mock_config, trained_model, sample_data):
        """Test visualization creation."""
        evaluator = ModelEvaluator(mock_config)

        model = trained_model.model
        fe = trained_model.feature_engineer
        X_test = sample_data.drop(columns=["target"]).iloc[800:]
        y_test = sample_data["target"].iloc[800:]

        # Mock plt to avoid showing plots
        mock_fig = MagicMock()
        mock_plt.figure.return_value = mock_fig
        mock_plt.subplots.return_value = (mock_fig, [MagicMock(), MagicMock()])

        results = evaluator.evaluate(model, fe, X_test, y_test, "test")

        assert "metrics" in results
        assert "visualizations" in results
        assert "confusion_matrix" in results["visualizations"]


class TestModelRegistry:
    """Tests for ModelRegistry class."""

    @patch("src.models.registry.MlflowClient")
    def test_init(self, mock_client, mock_config):
        """Test initialization."""
        registry = ModelRegistry(mock_config)
        assert registry.config == mock_config
        mock_client.assert_called_once()

    @patch("src.models.registry.mlflow")
    @patch("src.models.registry.MlflowClient")
    def test_register_model(self, mock_client, mock_mlflow, mock_config):
        """Test model registration."""
        mock_mv = MagicMock()
        mock_mv.version = "1"
        mock_mlflow.register_model.return_value = mock_mv

        registry = ModelRegistry(mock_config)
        version = registry.register_model("test_run_id")

        assert version == "1"
        mock_mlflow.register_model.assert_called_once()

    @patch("src.models.registry.MlflowClient")
    def test_get_latest_version(self, mock_client, mock_config):
        """Test getting latest version."""
        mock_version = MagicMock()
        mock_version.version = 2
        mock_client.return_value.get_latest_versions.return_value = [mock_version]

        registry = ModelRegistry(mock_config)
        version = registry.get_latest_version("TestModel", "Staging")

        assert version == 2