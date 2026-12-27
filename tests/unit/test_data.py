"""
Unit tests for data module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.data.ingestion import DataIngestion
from src.data.validation import DataValidator, ValidationSeverity
from src.config import DataConfig


class TestDataIngestion:
    """Tests for DataIngestion class."""

    def test_init(self, mock_config):
        """Test initialization."""
        ingestion = DataIngestion(mock_config.data)
        assert ingestion.config == mock_config.data
        assert ingestion.raw_path.exists()
        assert ingestion.processed_path.exists()

    def test_split_data(self, sample_data, mock_config):
        """Test data splitting."""
        ingestion = DataIngestion(mock_config.data)
        X_train, X_test, y_train, y_test = ingestion.split_data(sample_data)

        assert len(X_train) + len(X_test) == len(sample_data)
        assert "target" not in X_train.columns
        assert "target" not in X_test.columns
        assert y_train.name == "target"
        assert y_test.name == "target"

    def test_split_data_stratify(self, sample_data_imbalanced, mock_config):
        """Test stratified splitting preserves class distribution."""
        ingestion = DataIngestion(mock_config.data)
        X_train, X_test, y_train, y_test = ingestion.split_data(sample_data_imbalanced)

        train_ratio = (y_train == 1).mean()
        test_ratio = (y_test == 1).mean()
        original_ratio = (sample_data_imbalanced["target"] == 1).mean()

        # Should be close to original ratio
        assert abs(train_ratio - original_ratio) < 0.05
        assert abs(test_ratio - original_ratio) < 0.05

    def test_save_load_processed_data(self, sample_data, mock_config, temp_dir):
        """Test saving and loading processed data."""
        ingestion = DataIngestion(mock_config.data)
        X_train, X_test, y_train, y_test = ingestion.split_data(sample_data)

        ingestion.save_processed_data(X_train, X_test, y_train, y_test)
        X_train_loaded, X_test_loaded, y_train_loaded, y_test_loaded = ingestion.load_processed_data()

        pd.testing.assert_frame_equal(X_train, X_train_loaded)
        pd.testing.assert_frame_equal(X_test, X_test_loaded)
        pd.testing.assert_series_equal(y_train, y_train_loaded)
        pd.testing.assert_series_equal(y_test, y_test_loaded)


class TestDataValidator:
    """Tests for DataValidator class."""

    def test_check_schema_pass(self, sample_data):
        """Test schema check passes with correct columns."""
        validator = DataValidator()
        expected = list(sample_data.columns)
        result = validator.check_schema(sample_data, expected)

        assert result.passed
        assert result.severity == ValidationSeverity.INFO

    def test_check_schema_fail_missing(self, sample_data):
        """Test schema check fails with missing columns."""
        validator = DataValidator()
        result = validator.check_schema(sample_data, ["nonexistent_column"])

        assert not result.passed
        assert result.severity == ValidationSeverity.ERROR
        assert "nonexistent_column" in result.details["missing"]

    def test_check_missing_values(self, sample_data):
        """Test missing values check."""
        validator = DataValidator()
        # Add missing values
        df = sample_data.copy()
        df.loc[0, "feature_1"] = np.nan

        result = validator.check_missing_values(df, threshold=0.1)
        assert result.passed  # Only 1 missing out of 1000

        # Add many missing values
        df.loc[:100, "feature_1"] = np.nan
        result = validator.check_missing_values(df, threshold=0.05)
        assert not result.passed
        assert "feature_1" in result.details["high_missing_columns"]

    def test_check_duplicates(self, sample_data):
        """Test duplicate detection."""
        validator = DataValidator()
        df = pd.concat([sample_data, sample_data.iloc[:10]])

        result = validator.check_duplicates(df)
        assert not result.passed
        assert result.details["duplicate_count"] == 10

    def test_check_target_distribution(self, sample_data, sample_data_imbalanced):
        """Test target distribution check."""
        validator = DataValidator(config=DataConfig(target_column="target"))

        # Balanced data should pass
        result = validator.check_target_distribution(sample_data)
        assert result.passed

        # Imbalanced data might warn
        result = validator.check_target_distribution(sample_data_imbalanced, min_class_samples=5)
        # With 5% of 1000 = 50 samples, should pass with min_class_samples=5

    def test_check_data_types(self, sample_data):
        """Test data type checking."""
        validator = DataValidator()
        expected = {
            "feature_1": "float",
            "feature_2": "float",
            "feature_3": "object",
            "feature_4": "object",
            "feature_5": "float",
            "target": "int",
        }
        result = validator.check_data_types(sample_data, expected)
        assert result.passed

    def test_check_outliers(self, sample_data):
        """Test outlier detection."""
        validator = DataValidator()
        df = sample_data.copy()
        # Add extreme outlier
        df.loc[0, "feature_1"] = 1000

        result = validator.check_outliers(df, method="iqr", threshold=1.5)
        # Should detect outlier but not fail (info severity)
        assert result.severity == ValidationSeverity.INFO
        assert result.details["total_outliers"] > 0

    def test_validate_all(self, sample_data):
        """Test running all validations."""
        validator = DataValidator(config=DataConfig(target_column="target"))
        results = validator.validate(sample_data)

        assert len(results) == 6  # All 6 checks
        summary = validator.get_summary()
        assert summary["overall_status"] == "PASSED"
        assert summary["passed"] == 6