"""Regression tests for the portfolio demo dataset configuration."""

from pathlib import Path

import pandas as pd
import yaml

from src.config import DataConfig
from src.data.ingestion import DataIngestion


def test_credit_g_config_uses_the_openml_target_column(tmp_path):
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    data_values = {
        **config["data"],
        "raw_path": str(tmp_path / "raw"),
        "processed_path": str(tmp_path / "processed"),
    }
    data_config = DataConfig(**data_values)
    frame = pd.DataFrame(
        {
            "checking_status": ["<0", "0<=X<200"] * 20,
            "duration": list(range(1, 21)) * 2,
            "class": ["good", "bad"] * 20,
        }
    )

    ingestion = DataIngestion(data_config)
    X_train, X_test, y_train, y_test = ingestion.split_data(frame)

    assert data_config.target_column == "class"
    assert "class" not in X_train.columns
    assert len(X_train) + len(X_test) == len(frame)
    assert set(y_train.unique()) == {"good", "bad"}
    assert set(y_test.unique()) == {"good", "bad"}
