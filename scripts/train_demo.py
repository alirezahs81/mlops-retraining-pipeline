"""Train the demo model inside the project's pinned Docker runtime."""

from __future__ import annotations

import json

from src.config import load_config
from src.data.ingestion import DataIngestion
from src.models.trainer import ModelTrainer


def main() -> None:
    config = load_config("configs/config.yaml")
    ingestion = DataIngestion(config.data)
    X_train, X_test, y_train, y_test = ingestion.run_ingestion_pipeline("credit-g")

    results = ModelTrainer(config).train(
        X_train,
        y_train,
        X_test,
        y_test,
        run_name="portfolio_demo_credit_g",
    )

    summary = {
        "status": "success",
        "dataset": "credit-g",
        "target_column": config.data.target_column,
        "run_id": results["run_id"],
        "train_metrics": results.get("train_metrics", {}),
        "validation_metrics": results.get("val_metrics", {}),
        "model_path": results.get("metadata", {}).get("artifact_path"),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
