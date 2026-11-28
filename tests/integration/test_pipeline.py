"""
Integration tests for the full pipeline.
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.data.ingestion import DataIngestion
from src.features.engineering import FeatureEngineer
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.monitoring.drift_detector import DriftDetector
from src.monitoring.performance_monitor import PerformanceMonitor


class TestFullPipeline:
    """Integration tests for the complete ML pipeline."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample data."""
        np.random.seed(42)
        n = 1000
        return pd.DataFrame({
            "feature_1": np.random.normal(0, 1, n),
            "feature_2": np.random.normal(5, 2, n),
            "feature_3": np.random.choice(["A", "B", "C"], n),
            "feature_4": np.random.choice(["X", "Y"], n),
            "target": np.random.choice([0, 1], n, p=[0.7, 0.3]),
        })

    @patch("src.models.trainer.mlflow")
    def test_end_to_end_training(self, mock_mlflow, sample_data, mock_config):
        """Test complete training pipeline."""
        # Mock MLflow
        mock_run = MagicMock()
        mock_run.info.run_id = "integration_test_run"
        mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

        # 1. Data Ingestion
        ingestion = DataIngestion(mock_config.data)
        X_train, X_test, y_train, y_test = ingestion.split_data(sample_data)
        ingestion.save_processed_data(X_train, X_test, y_train, y_test)

        # 2. Feature Engineering
        fe = FeatureEngineer(mock_config)
        X_train_transformed = fe.fit_transform(X_train, y_train)
        X_test_transformed = fe.transform(X_test)

        # 3. Model Training
        trainer = ModelTrainer(mock_config)
        results = trainer.train(X_train, y_train, X_test, y_test, run_name="integration_test")

        assert results["model"] is not None
        assert results["run_id"] == "integration_test_run"

        # 4. Model Evaluation
        evaluator = ModelEvaluator(mock_config)
        eval_results = evaluator.evaluate(
            results["model"], results["feature_engineer"], X_test, y_test
        )

        assert "metrics" in eval_results
        assert "test_accuracy" in eval_results["metrics"]
        assert eval_results["metrics"]["test_accuracy"] >= 0

        # 5. Performance Monitoring
        monitor = PerformanceMonitor(mock_config)
        monitor.log_performance(
            model_version=mock_config.model.version,
            run_id=results["run_id"],
            metrics=eval_results["metrics"],
            data_size=len(X_train),
        )

        latest = monitor.get_latest_performance()
        assert latest.run_id == results["run_id"]

    @patch("src.monitoring.drift_detector.Report")
    @patch("src.monitoring.drift_detector.TestSuite")
    def test_drift_detection_pipeline(self, mock_test_suite, mock_report, sample_data, mock_config):
        """Test drift detection pipeline."""
        # Mock Evidently
        mock_report_instance = MagicMock()
        mock_report.return_value = mock_report_instance
        mock_report_instance.as_dict.return_value = {
            "metrics": [{
                "metric": "DatasetDriftMetric",
                "result": {
                    "number_of_columns": 5,
                    "number_of_drifted_columns": 0,
                    "share_of_drifted_columns": 0.0,
                },
            }]
        }
        mock_test_instance = MagicMock()
        mock_test_suite.return_value = mock_test_instance
        mock_test_instance.as_dict.return_value = {"tests": []}

        # Split data
        ingestion = DataIngestion(mock_config.data)
        X_train, X_test, y_train, y_test = ingestion.split_data(sample_data)
        train_df = X_train.copy()
        train_df["target"] = y_train

        # Detect drift (using same data = no drift)
        detector = DriftDetector(mock_config)
        detector.set_reference_data(train_df)
        detector.set_current_data(train_df)

        results = detector.detect_data_drift()

        assert results["drift_detected"] is False
        assert results["drift_share"] == 0.0

        should_retrain, reason = detector.should_retrain(results)
        assert not should_retrain

    def test_retraining_trigger_logic(self, mock_config, sample_data):
        """Test retraining trigger decision logic."""
        from src.monitoring.drift_detector import DriftDetector
        from src.monitoring.performance_monitor import PerformanceMonitor

        # Scenario 1: Drift detected -> retrain
        detector = DriftDetector(mock_config)
        drift_results = {"drift_detected": True, "drift_share": 0.4, "column_drifts": {}, "test_results": {}}
        should_retrain, _ = detector.should_retrain(drift_results)
        assert should_retrain

        # Scenario 2: Performance drop -> retrain
        monitor = PerformanceMonitor(mock_config)
        mock_config.retraining.triggers = [
            MagicMock(type="performance_drop", config={"metric": "f1", "threshold": 0.05})
        ]
        monitor.log_performance("1.0", "run1", {"f1": 0.9}, 1000)
        monitor.log_performance("1.1", "run2", {"f1": 0.84}, 1000)  # > 5% drop
        should_retrain, _ = monitor.should_retrain()
        assert should_retrain

        # Scenario 3: No triggers -> no retrain
        drift_results = {"drift_detected": False, "drift_share": 0.1, "column_drifts": {}, "test_results": {}}
        should_retrain, _ = detector.should_retrain(drift_results)
        assert not should_retrain


class TestPipelineComponents:
    """Tests for individual pipeline components working together."""

    def test_feature_engineer_consistency(self, sample_data, mock_config):
        """Test feature engineer produces consistent transforms."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        y = sample_data["target"]

        X_transformed1 = fe.fit_transform(X, y)
        X_transformed2 = fe.transform(X)

        np.testing.assert_array_equal(X_transformed1, X_transformed2)

    def test_model_prediction_format(self, sample_data, mock_config):
        """Test model predictions have correct format."""
        with patch("src.models.trainer.mlflow") as mock_mlflow:
            mock_run = MagicMock()
            mock_run.info.run_id = "test"
            mock_mlflow.start_run.return_value.__enter__.return_value = mock_run

            ingestion = DataIngestion(mock_config.data)
            X_train, X_test, y_train, y_test = ingestion.split_data(sample_data)

            trainer = ModelTrainer(mock_config)
            results = trainer.train(X_train, y_train, X_test, y_test)

            # Make predictions
            model = results["model"]
            fe = results["feature_engineer"]
            X_test_transformed = fe.transform(X_test)
            preds = model.predict(X_test_transformed)

            assert len(preds) == len(X_test)
            assert set(np.unique(preds)).issubset({0, 1})  # Binary classification