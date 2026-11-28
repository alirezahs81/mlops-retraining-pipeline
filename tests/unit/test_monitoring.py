"""
Unit tests for monitoring module.
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

from src.monitoring.drift_detector import DriftDetector
from src.monitoring.performance_monitor import PerformanceMonitor, PerformanceSnapshot


class TestDriftDetector:
    """Tests for DriftDetector class."""

    def test_init(self, mock_config):
        """Test initialization."""
        detector = DriftDetector(mock_config)
        assert detector.config == mock_config
        assert detector.reference_data is None
        assert detector.current_data is None

    def test_set_data(self, mock_config, sample_data):
        """Test setting reference and current data."""
        detector = DriftDetector(mock_config)

        detector.set_reference_data(sample_data)
        assert detector.reference_data is not None
        assert len(detector.reference_data) == len(sample_data)

        detector.set_current_data(sample_data)
        assert detector.current_data is not None
        assert len(detector.current_data) == len(sample_data)

    @patch("src.monitoring.drift_detector.Report")
    @patch("src.monitoring.drift_detector.TestSuite")
    def test_detect_data_drift(self, mock_test_suite, mock_report, mock_config, sample_data):
        """Test data drift detection."""
        # Mock Evidently report
        mock_report_instance = MagicMock()
        mock_report.return_value = mock_report_instance
        mock_report_instance.as_dict.return_value = {
            "metrics": [
                {
                    "metric": "DatasetDriftMetric",
                    "result": {
                        "number_of_columns": 5,
                        "number_of_drifted_columns": 1,
                        "share_of_drifted_columns": 0.2,
                    },
                }
            ]
        }

        # Mock test suite
        mock_test_instance = MagicMock()
        mock_test_suite.return_value = mock_test_instance
        mock_test_instance.as_dict.return_value = {"tests": []}

        detector = DriftDetector(mock_config)
        detector.set_reference_data(sample_data)
        detector.set_current_data(sample_data)

        results = detector.detect_data_drift()

        assert "n_features" in results
        assert "n_drifted_features" in results
        assert "drift_share" in results
        assert "drift_detected" in results

    def test_should_retrain_no_drift(self, mock_config):
        """Test retraining decision with no drift."""
        detector = DriftDetector(mock_config)

        drift_results = {
            "drift_detected": False,
            "drift_share": 0.1,
            "column_drifts": {},
            "test_results": {},
        }

        should_retrain, reason = detector.should_retrain(drift_results)
        assert not should_retrain
        assert "No drift detected" in reason

    def test_should_retrain_with_drift(self, mock_config):
        """Test retraining decision with drift."""
        detector = DriftDetector(mock_config)

        drift_results = {
            "drift_detected": True,
            "drift_share": 0.4,
            "column_drifts": {"feature_1": {"drift_detected": True, "drift_score": 0.6}},
            "test_results": {"TestShareOfDriftedColumns": {"status": "FAIL"}},
        }

        should_retrain, reason = detector.should_retrain(drift_results)
        assert should_retrain
        assert "Data drift detected" in reason

    def test_generate_drift_summary(self, mock_config):
        """Test drift summary generation."""
        detector = DriftDetector(mock_config)

        drift_results = {
            "n_features": 10,
            "n_drifted_features": 2,
            "drift_share": 0.2,
            "drift_detected": True,
            "column_drifts": {
                "feature_1": {"drift_detected": True, "drift_score": 0.8, "stattest": "ks"},
                "feature_2": {"drift_detected": True, "drift_score": 0.5, "stattest": "ks"},
            },
        }

        summary = detector.generate_drift_summary(drift_results)
        assert "DRIFT DETECTION SUMMARY" in summary
        assert "feature_1" in summary
        assert "0.800" in summary


class TestPerformanceMonitor:
    """Tests for PerformanceMonitor class."""

    def test_init(self, mock_config, temp_dir):
        """Test initialization."""
        monitor = PerformanceMonitor(mock_config)
        assert monitor.config == mock_config
        assert monitor.snapshots == []

    def test_log_performance(self, mock_config, temp_dir):
        """Test logging performance."""
        monitor = PerformanceMonitor(mock_config)

        snapshot = monitor.log_performance(
            model_version="1.0",
            run_id="test_run",
            metrics={"accuracy": 0.9, "f1": 0.85},
            data_size=1000,
            metadata={"test": True},
        )

        assert isinstance(snapshot, PerformanceSnapshot)
        assert snapshot.model_version == "1.0"
        assert snapshot.metrics["accuracy"] == 0.9
        assert len(monitor.snapshots) == 1

    def test_get_latest_performance(self, mock_config, temp_dir):
        """Test getting latest performance."""
        monitor = PerformanceMonitor(mock_config)

        monitor.log_performance("1.0", "run1", {"f1": 0.8}, 1000)
        monitor.log_performance("1.1", "run2", {"f1": 0.85}, 1100)

        latest = monitor.get_latest_performance("1.1")
        assert latest.model_version == "1.1"
        assert latest.metrics["f1"] == 0.85

        # Without version filter
        latest_all = monitor.get_latest_performance()
        assert latest_all.model_version == "1.1"

    def test_get_performance_history(self, mock_config, temp_dir):
        """Test getting performance history."""
        monitor = PerformanceMonitor(mock_config)

        monitor.log_performance("1.0", "run1", {"f1": 0.8}, 1000)
        monitor.log_performance("1.1", "run2", {"f1": 0.85}, 1100)
        monitor.log_performance("1.2", "run3", {"f1": 0.82}, 1200)

        history = monitor.get_performance_history(limit=2)
        assert len(history) == 2
        assert history[0].model_version == "1.2"
        assert history[1].model_version == "1.1"

    def test_detect_performance_drop(self, mock_config, temp_dir):
        """Test performance drop detection."""
        monitor = PerformanceMonitor(mock_config)

        # Log baseline
        monitor.log_performance("1.0", "run1", {"f1": 0.9}, 1000)
        # Log current (5% drop)
        monitor.log_performance("1.1", "run2", {"f1": 0.855}, 1000)

        result = monitor.detect_performance_drop(metric="f1", threshold=0.05, model_version="1.1")

        assert result["drop_detected"]
        assert result["metric"] == "f1"
        assert result["relative_drop"] > 0.05

    def test_detect_performance_drop_no_drop(self, mock_config, temp_dir):
        """Test no performance drop."""
        monitor = PerformanceMonitor(mock_config)

        monitor.log_performance("1.0", "run1", {"f1": 0.9}, 1000)
        monitor.log_performance("1.1", "run2", {"f1": 0.91}, 1000)

        result = monitor.detect_performance_drop(metric="f1", threshold=0.05, model_version="1.1")

        assert not result["drop_detected"]

    def test_get_performance_trends(self, mock_config, temp_dir):
        """Test performance trends."""
        monitor = PerformanceMonitor(mock_config)

        # Log multiple points
        for i, f1 in enumerate([0.8, 0.82, 0.84, 0.85, 0.86]):
            monitor.log_performance(f"1.{i}", f"run{i}", {"f1": f1}, 1000)

        trends = monitor.get_performance_trends("f1", window=5)
        assert trends["trend"] == "improving"
        assert trends["slope"] > 0
        assert len(trends["values"]) == 5

    def test_should_retrain_performance(self, mock_config, temp_dir):
        """Test retraining decision based on performance."""
        monitor = PerformanceMonitor(mock_config)

        # Configure performance trigger
        mock_config.retraining.triggers = [
            Mock(type="performance_drop", config={"metric": "f1", "threshold": 0.05})
        ]

        monitor.log_performance("1.0", "run1", {"f1": 0.9}, 1000)
        monitor.log_performance("1.1", "run2", {"f1": 0.85}, 1000)  # ~5.5% drop

        should_retrain, reason = monitor.should_retrain()
        assert should_retrain
        assert "f1 dropped" in reason

    def test_generate_monitoring_report(self, mock_config, temp_dir):
        """Test monitoring report generation."""
        monitor = PerformanceMonitor(mock_config)

        monitor.log_performance("1.0", "run1", {"accuracy": 0.9, "f1": 0.85}, 1000)
        monitor.log_performance("1.1", "run2", {"accuracy": 0.92, "f1": 0.88}, 1100)

        report = monitor.generate_monitoring_report()
        assert "PERFORMANCE MONITORING REPORT" in report
        assert "1.0" in report
        assert "1.1" in report