"""
Model training module with MLflow experiment tracking.
"""
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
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
    - Model persistence
    """

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.model_config = self.config.model
        self.mlflow_config = self.config.mlflow

        self.model = None
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.run_id: Optional[str] = None
        self.is_fitted = False

        # Ensure MLflow tracking URI is set
        mlflow.set_tracking_uri(self.mlflow_config.tracking_uri)
        mlflow.set_experiment(self.mlflow_config.experiment_name)

    def get_model(self):
        """Initialize and return the model based on config."""
        params = dict(self.model_config.hyperparameters or {})

        if self.model_config.task_type == "classification":
            # Sensible defaults for binary classification
            params.setdefault("objective", "binary:logistic")
            params.setdefault("eval_metric", "logloss")
            params.setdefault("use_label_encoder", False)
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
        """
        Full training pipeline:
        1. Fit feature engineer
        2. Transform features
        3. Cross-validate
        4. Train final model
        5. Evaluate on train / validation
        6. Log everything to MLflow
        """
        run_name = run_name or f"train_{self.model_config.name}"

        with mlflow.start_run(run_name=run_name) as run:
            self.run_id = run.info.run_id

            # Feature engineering
            self.feature_engineer = FeatureEngineer(self.config)
            X_train_t = self.feature_engineer.fit_transform(X_train, y_train)
            y_train_t = self.feature_engineer.transform_target(y_train)

            # Log hyperparameters
            mlflow.log_params(self.model_config.hyperparameters or {})
            mlflow.log_param("model_name", self.model_config.name)
            mlflow.log_param("task_type", self.model_config.task_type)
            mlflow.log_param("n_features", X_train_t.shape[1])
            mlflow.log_param("n_train_samples", len(X_train_t))

            # Cross-validation
            cv_metrics = self._cross_validate(X_train_t, y_train_t)
            for k, v in cv_metrics.items():
                mlflow.log_metric(f"cv_{k}", v)

            # Train final model
            self.model = self.get_model()
            self.model.fit(X_train_t, y_train_t)
            self.is_fitted = True

            # Train metrics
            train_metrics = self._evaluate_split(
                X_train_t, y_train_t, prefix="train"
            )
            for k, v in train_metrics.items():
                mlflow.log_metric(k, v)

            # Validation metrics
            val_metrics: Dict[str, float] = {}
            if X_test is not None and y_test is not None:
                X_test_t = self.feature_engineer.transform(X_test)
                y_test_t = self.feature_engineer.transform_target(y_test)
                val_metrics = self._evaluate_split(
                    X_test_t, y_test_t, prefix="val"
                )
                for k, v in val_metrics.items():
                    mlflow.log_metric(k, v)

            # Log model artifact
            if self.model_config.task_type == "classification":
                mlflow.xgboost.log_model(self.model, "model")
            else:
                mlflow.sklearn.log_model(self.model, "model")

            # Persist feature engineer alongside model
            fe_path = Path(self.config.data.processed_path) / "feature_engineer.joblib"
            fe_path.parent.mkdir(parents=True, exist_ok=True)
            self.feature_engineer.save(str(fe_path))
            mlflow.log_artifact(str(fe_path), artifact_path="feature_engineer")

            # Also save a combined joblib for serving convenience
            model_path = Path(self.config.serving.model_path)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "model": self.model,
                    "feature_engineer": self.feature_engineer,
                    "run_id": self.run_id,
                    "model_config": self.model_config.model_dump()
                    if hasattr(self.model_config, "model_dump")
                    else dict(self.model_config),
                },
                model_path,
            )
            mlflow.log_artifact(str(model_path), artifact_path="serving")

            results = {
                "model": self.model,
                "feature_engineer": self.feature_engineer,
                "run_id": self.run_id,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "cv_metrics": cv_metrics,
            }

            print(f"Training completed. Run ID: {self.run_id}")
            print(f"Train metrics: {train_metrics}")
            if val_metrics:
                print(f"Val metrics: {val_metrics}")

            return results

    def _cross_validate(
        self, X: np.ndarray, y: np.ndarray, cv: int = 5
    ) -> Dict[str, float]:
        """Run stratified cross-validation and return mean/std metrics."""
        model = self.get_model()

        scoring = {
            "accuracy": "accuracy",
            "f1": "f1_weighted",
            "precision": "precision_weighted",
            "recall": "recall_weighted",
        }

        # ROC-AUC only for binary / multilabel with predict_proba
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
        """Compute metrics on a single split."""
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

        # Probability-based metrics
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
        """Load a previously trained model from an MLflow run."""
        self.run_id = run_id
        model_uri = f"runs:/{run_id}/model"

        try:
            self.model = mlflow.xgboost.load_model(model_uri)
        except Exception:
            self.model = mlflow.sklearn.load_model(model_uri)

        # Try to load feature engineer from artifacts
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
        """Generate predictions."""
        if not self.is_fitted or self.model is None:
            raise ValueError("Model is not fitted. Call train() or load_model() first.")
        if self.feature_engineer is None:
            raise ValueError("Feature engineer is missing.")
        X_t = self.feature_engineer.transform(X)
        return self.model.predict(X_t)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate class probabilities."""
        if not self.is_fitted or self.model is None:
            raise ValueError("Model is not fitted. Call train() or load_model() first.")
        if self.feature_engineer is None:
            raise ValueError("Feature engineer is missing.")
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("Model does not support predict_proba.")
        X_t = self.feature_engineer.transform(X)
        return self.model.predict_proba(X_t)
