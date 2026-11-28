"""
Pytest configuration and fixtures.
"""
import os
import pytest

# MLflow: allow file store on newer versions
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil


@pytest.fixture(scope="session")
def sample_data():
    """Generate sample dataset for testing."""
    np.random.seed(42)
    n_samples = 1000

    data = {
        "feature_1": np.random.normal(0, 1, n_samples),
        "feature_2": np.random.normal(5, 2, n_samples),
        "feature_3": np.random.choice(["A", "B", "C"], n_samples),
        "feature_4": np.random.choice(["X", "Y"], n_samples),
        "feature_5": np.random.exponential(1, n_samples),
        "target": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    }
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def sample_data_imbalanced():
    """Generate imbalanced sample dataset."""
    np.random.seed(42)
    n_samples = 1000

    data = {
        "feature_1": np.random.normal(0, 1, n_samples),
        "feature_2": np.random.normal(5, 2, n_samples),
        "target": np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
    }
    return pd.DataFrame(data)


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


@pytest.fixture
def mock_config(temp_dir):
    """Create mock configuration for testing."""
    from src.config import Settings, DataConfig, ModelConfig, MLflowConfig, MonitoringConfig

    # Ensure processed dir exists (trainer/feature engineer write here)
    (temp_dir / "data" / "processed").mkdir(parents=True, exist_ok=True)

    config = Settings(
        data=DataConfig(
            raw_path=str(temp_dir / "data" / "raw"),
            processed_path=str(temp_dir / "data" / "processed"),
        ),
        model=ModelConfig(
            name="test_model",
            version="1.0.0",
            hyperparameters={"n_estimators": 10, "max_depth": 3},
        ),
        mlflow=MLflowConfig(
            tracking_uri=str(temp_dir / "mlruns"),
            artifact_uri=str(temp_dir / "mlartifacts"),
        ),
        monitoring=MonitoringConfig(
            history_path=str(temp_dir / "monitoring" / "performance_history.json"),
        ),
    )
    return config


@pytest.fixture
def trained_model(sample_data, mock_config):
    """Train a simple model for testing."""
    from src.features.engineering import FeatureEngineer
    from src.models.trainer import ModelTrainer

    # Split data
    X = sample_data.drop(columns=["target"])
    y = sample_data["target"]

    # Train
    fe = FeatureEngineer(mock_config)
    X_transformed = fe.fit_transform(X, y)

    trainer = ModelTrainer(mock_config)
    trainer.model = trainer.get_model()
    trainer.model.fit(X_transformed, fe.transform_target(y))
    trainer.feature_engineer = fe
    trainer.is_fitted = True

    return trainer


# Pytest markers
def pytest_configure(config):
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "slow: Slow tests")
    config.addinivalue_line("markers", "requires_mlflow: Tests requiring MLflow server")
    config.addinivalue_line("markers", "requires_dvc: Tests requiring DVC remote")