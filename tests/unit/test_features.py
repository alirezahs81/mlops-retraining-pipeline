"""
Unit tests for features module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.features.engineering import FeatureEngineer, CustomFeatureTransformer


class TestFeatureEngineer:
    """Tests for FeatureEngineer class."""

    def test_init(self, mock_config):
        """Test initialization."""
        fe = FeatureEngineer(mock_config)
        assert fe.config == mock_config
        assert not fe.is_fitted

    def test_identify_feature_types(self, sample_data, mock_config):
        """Test feature type identification."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        numeric, categorical = fe.identify_feature_types(X)

        assert "feature_1" in numeric
        assert "feature_2" in numeric
        assert "feature_5" in numeric
        assert "feature_3" in categorical
        assert "feature_4" in categorical

    def test_build_preprocessor(self, sample_data, mock_config):
        """Test preprocessor building."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        fe.identify_feature_types(X)
        preprocessor = fe.build_preprocessor()

        assert preprocessor is not None
        assert hasattr(preprocessor, "transformers")

    def test_fit_transform(self, sample_data, mock_config):
        """Test fit and transform."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        y = sample_data["target"]

        X_transformed = fe.fit_transform(X, y)

        assert fe.is_fitted
        assert X_transformed.shape[0] == X.shape[0]
        assert X_transformed.shape[1] > 0  # Features expanded due to one-hot

    def test_transform_without_fit(self, sample_data, mock_config):
        """Test transform without fit raises error."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])

        with pytest.raises(ValueError, match="not fitted"):
            fe.transform(X)

    def test_get_feature_names(self, sample_data, mock_config):
        """Test getting feature names."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        y = sample_data["target"]

        fe.fit_transform(X, y)
        names = fe.get_feature_names()

        assert isinstance(names, list)
        assert len(names) == fe.preprocessor.transform(X).shape[1]

    def test_save_load(self, sample_data, mock_config, temp_dir):
        """Test saving and loading feature engineer."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        y = sample_data["target"]

        fe.fit_transform(X, y)
        save_path = temp_dir / "feature_engineer.joblib"
        fe.save(str(save_path))

        fe_loaded = FeatureEngineer.load(str(save_path))
        assert fe_loaded.is_fitted
        assert fe_loaded.numeric_features == fe.numeric_features
        assert fe_loaded.categorical_features == fe.categorical_features

    def test_transform_target(self, sample_data, mock_config):
        """Test target transformation."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        y = sample_data["target"]

        fe.fit_transform(X, y)
        y_transformed = fe.transform_target(y)

        assert isinstance(y_transformed, np.ndarray)
        assert len(y_transformed) == len(y)

    def test_inverse_transform_target(self, sample_data, mock_config):
        """Test inverse target transformation."""
        fe = FeatureEngineer(mock_config)
        X = sample_data.drop(columns=["target"])
        y = sample_data["target"]

        fe.fit_transform(X, y)
        y_transformed = fe.transform_target(y)
        y_inverse = fe.inverse_transform_target(y_transformed)

        np.testing.assert_array_equal(y.values, y_inverse)


class TestCustomFeatureTransformer:
    """Tests for CustomFeatureTransformer."""

    def test_fit(self, sample_data):
        """Test fit method."""
        transformer = CustomFeatureTransformer(features_to_create=["ratio"])
        transformer.fit(sample_data.drop(columns=["target"]))
        # Should not raise

    def test_transform_creates_features(self, sample_data):
        """Test transform creates new features."""
        transformer = CustomFeatureTransformer(features_to_create=["ratio", "interaction", "polynomial"])
        X = sample_data.drop(columns=["target"])
        X_new = transformer.transform(X)

        assert "feature_ratio" in X_new.columns
        assert "feature_interaction" in X_new.columns
        assert "feature_1_squared" in X_new.columns