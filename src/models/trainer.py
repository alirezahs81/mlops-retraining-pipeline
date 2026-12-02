"""
Model training module with MLflow experiment tracking.
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import joblib
import xgboost as xgb

from src.config import get_settings
from src.features.engineering import FeatureEngineer


class ModelTrainer:
    """
    Trains classification/regression models with:
    - Feature engineering integration
    - Cross-validation
    - MLflow experiment tracking
    - Model persistence + metadata.json for serving
    """

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.model_config = self.config.model
        self.mlflow_config = self.config.mlflow

        self.model = None
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.run_id: Optional[str] = None
        self.is_fitted = False

        mlflow.set_tracking_uri(self.mlflow_config.tracking_uri)
        mlflow.set_experiment(self.mlflow_config.experiment_name)

    def get_model(self):
        """Initialize and return the model based on config."""
        params = dict(self.model_config.hyperparameters or {})
        params.pop("use_label_encoder", None)

        if self.model_config.task_type == "classification":
            params.setdefault("objective", "binary:logistic")
            params.setdefault("eval_metric", "logloss")
            model = xgb.XGBClassifier(**params)
        else:
            params.setdefault("objective", "reg:squarederror")
            model = xgb.XGBRegressor(**params)

        return model

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: Optional[pd.DataFrame] = None,
        y_test: Optional[pd.Series] = None,
        run_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Full training pipeline with MLflow + serving artifacts."""
        run_name = run_name or f"train_{self.model_config.name}"
        trained_at = datetime.now(timezone.utc).isoformat()

        with mlflow.start_run(run_name=run_name) as run:
            self.run_id = run.info.run_id

            self.feature_engineer = FeatureEngineer(self.config)
            X_train_t = self.feature_engineer.fit_transform(X_train, y_train)
            y_train_t = self.feature_engineer.transform_target(y_train)

            mlflow.log_params(self.model_config.hyperparameters or {})
            mlflow.log_param("model_name", self.model_config.name)
            mlflow.log_param("task_type", self.model_config.task_type)
            mlflow.log_param("n_features", X_train_t.shape[1])
            mlflow.log_param("n_train_samples", len(X_train_t))

            cv_metrics = self._cross_validate(X_train_t, y_train_t)
            for k, v in cv_metrics.items():
                mlflow.log_metric(f"cv_{k}", v)

            self.model = self.get_model()
            self.model.fit(X_train_t, y_train_t)
            self.is_fitted = True

            train_metrics = self._evaluate_split(X_train_t, y_train_t, prefix="train")
            for k, v in train_metrics.items():
                mlflow.log_metric(k, v)

            val_metrics: Dict[str, float] = {}
            if X_test is not None and y_test is not None:
                X_test_t = self.feature_engineer.transform(X_test)
                y_test_t = self.feature_engineer.transform_target(y_test)
                val_metrics = self._evaluate_split(X_test_t, y_test_t, prefix="val")
                for k, v in val_metrics.items():
                    mlflow.log_metric(k, v)

            if self.model_config.task_type == "classification":
                mlflow.xgboost.log_model(self.model, "model")
            else:
                mlflow.sklearn.log_model(self.model, "model")

            fe_path = Path(self.config.data.processed_path) / "feature_engineer.joblib"
            fe_path.parent.mkdir(parents=True, exist_ok=True)
            self.feature_engineer.save(str(fe_path))
            mlflow.log_artifact(str(fe_path), artifact_path="feature_engineer")

            model_path = Path(self.config.serving.model_path)
            model_path.parent.mkdir(parents=True, exist_ok=True)

            model_cfg = (
                self.model_config.model_dump()
                if hasattr(self.model_config, "model_dump")
                else dict(self.model_config)
            )

            joblib.dump(
                {
                    "model": self.model,
                    "feature_engineer": self.feature_engineer,
                    "run_id": self.run_id,
                    "model_config": model_cfg,
                },
                model_path,
            )
            mlflow.log_artifact(str(model_path), artifact_path="serving")

            # Rich metadata for /model/info and ops
            feature_names: list = []
            try:
                feature_names = self.feature_engineer.get_feature_names()
            except Exception:
                feature_names = []

            class_labels = None
            if getattr(self.feature_engineer, "label_encoder", None) is not None:
                try:
                    class_labels = [
                        str(c) for c in self.feature_engineer.label_encoder.classes_
                    ]
                except Exception:
                    class_labels = None

            # Prefer validation metrics for the summary surface
            summary_metrics = {**train_metrics, **val_metrics}
            # Flatten a short public metrics dict (drop noisy prefixes for UI)
            public_metrics = {
                k.replace("val_", "").replace("train_", ""): float(v)
                for k, v in (val_metrics or train_metrics).items()
            }

            metadata = {
                "model_name": self.model_config.name,
                "model_version": str(self.model_config.version),
                "task_type": self.model_config.task_type,
                "run_id": self.run_id,
                "run_name": run_name,
                "trained_at": trained_at,
                "loaded_at": trained_at,
                "n_train_samples": int(len(X_train_t)),
                "n_features": int(X_train_t.shape[1]),
                "feature_names": feature_names,
                "numeric_features": list(self.feature_engineer.numeric_features),
                "categorical_features": list(self.feature_engineer.categorical_features),
                "target_column": self.config.data.target_column,
                "class_labels": class_labels,
                "hyperparameters": dict(self.model_config.hyperparameters or {}),
                "metrics": public_metrics,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "cv_metrics": cv_metrics,
                "artifact_path": str(model_path),
            }

            meta_path = model_path.parent / "metadata.json"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, default=str)
            mlflow.log_artifact(str(meta_path), artifact_path="serving")

            results = {
                "model": self.model,
                "feature_engineer": self.feature_engineer,
                "run_id": self.run_id,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "cv_metrics": cv_metrics,
                "metadata": metadata,
            }

            print(f"Training completed. Run ID: {self.run_id}")
            print(f"Train metrics: {train_metrics}")
            if val_metrics:
                print(f"Val metrics: {val_metrics}")
            print(f"Metadata written: {meta_path}")

            return results

    def _cross_validate(
        self, X: np.ndarray, y: np.ndarray, cv: int = 5
    ) -> Dict[str, float]:
        model = self.get_model()

        scoring = {
            "accuracy": "accuracy",
            "f1": "f1_weighted",
            "precision": "precision_weighted",
            "recall": "recall_weighted",
        }

        try:
            if len(np.unique(y)) == 2:
                scoring["roc_auc"] = "roc_auc"
        except Exception:
            pass

        cv_splitter = StratifiedKFold(
            n_splits=cv, shuffle=True, random_state=self.config.data.random_state
        )

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv_splitter,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        results: Dict[str, float] = {}
        for key, values in scores.items():
            if key.startswith("test_"):
                metric_name = key.replace("test_", "")
                results[f"{metric_name}_mean"] = float(np.mean(values))
                results[f"{metric_name}_std"] = float(np.std(values))

        return results

    def _evaluate_split(
        self, X: np.ndarray, y: np.ndarray, prefix: str = "train"
    ) -> Dict[str, float]:
        y_pred = self.model.predict(X)
        metrics: Dict[str, float] = {
            f"{prefix}_accuracy": float(accuracy_score(y, y_pred)),
            f"{prefix}_f1_weighted": float(
                f1_score(y, y_pred, average="weighted", zero_division=0)
            ),
            f"{prefix}_precision_weighted": float(
                precision_score(y, y_pred, average="weighted", zero_division=0)
            ),
            f"{prefix}_recall_weighted": float(
                recall_score(y, y_pred, average="weighted", zero_division=0)
            ),
        }

        if hasattr(self.model, "predict_proba"):
            try:
                y_proba = self.model.predict_proba(X)
                if y_proba.ndim == 2 and y_proba.shape[1] == 2:
                    metrics[f"{prefix}_roc_auc"] = float(
                        roc_auc_score(y, y_proba[:, 1])
                    )
                elif y_proba.ndim == 2:
                    metrics[f"{prefix}_roc_auc"] = float(
                        roc_auc_score(y, y_proba, multi_class="ovr", average="weighted")
                    )
            except Exception:
                pass

        return metrics

    def load_model(self, run_id: str) -> "ModelTrainer":
        self.run_id = run_id
        model_uri = f"runs:/{run_id}/model"

        try:
            self.model = mlflow.xgboost.load_model(model_uri)
        except Exception:
            self.model = mlflow.sklearn.load_model(model_uri)

        client = mlflow.tracking.MlflowClient()
        try:
            local_path = client.download_artifacts(run_id, "feature_engineer")
            fe_file = Path(local_path)
            if fe_file.is_dir():
                candidates = list(fe_file.glob("*.joblib"))
                if candidates:
                    self.feature_engineer = FeatureEngineer.load(str(candidates[0]))
            elif fe_file.suffix == ".joblib":
                self.feature_engineer = FeatureEngineer.load(str(fe_file))
        except Exception as e:
            print(f"Warning: could not load feature engineer for run {run_id}: {e}")

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model is not fitted. Call train() or load_model() first.")
        if self.feature_engineer is None:
            raise ValueError("Feature engineer is missing.")
        X_t = self.feature_engineer.transform(X)
        return self.model.predict(X_t)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise ValueError("Model is not fitted. Call train() or load_model() first.")
        if self.feature_engineer is None:
            raise ValueError("Feature engineer is missing.")
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("Model does not support predict_proba.")
        X_t = self.feature_engineer.transform(X)
        return self.model.predict_proba(X_t)
