"""
Model evaluation module: metrics, visualizations, and MLflow logging.
"""
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)
import mlflow

from src.config import get_settings


class ModelEvaluator:
    """
    Evaluates trained models:
    - Classification / regression metrics
    - Confusion matrix, ROC, PR curves
    - Logging metrics & plots to MLflow
    """

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.model_config = self.config.model
        self.reports_path = Path("reports")
        self.reports_path.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        model,
        feature_engineer,
        X: pd.DataFrame,
        y: pd.Series,
        prefix: str = "test",
    ) -> Dict[str, Any]:
        """
        Full evaluation pipeline.

        Returns:
            {
                "metrics": {...},
                "visualizations": {"confusion_matrix": path, ...},
                "y_true": ...,
                "y_pred": ...,
                "y_proba": ... (optional),
            }
        """
        X_t = feature_engineer.transform(X)
        y_true = feature_engineer.transform_target(y)

        y_pred = model.predict(X_t)

        y_proba = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X_t)
            except Exception:
                y_proba = None

        metrics = self._calculate_metrics(y_true, y_pred, y_proba, prefix)
        visualizations = self._create_visualizations(
            y_true, y_pred, y_proba, prefix
        )

        return {
            "metrics": metrics,
            "visualizations": visualizations,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray],
        prefix: str,
    ) -> Dict[str, float]:
        """Compute standard classification metrics."""
        metrics: Dict[str, float] = {
            f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
            f"{prefix}_f1_weighted": float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            f"{prefix}_precision_weighted": float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            f"{prefix}_recall_weighted": float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
        }

        if y_proba is not None:
            try:
                if y_proba.ndim == 1:
                    metrics[f"{prefix}_roc_auc"] = float(roc_auc_score(y_true, y_proba))
                elif y_proba.ndim == 2 and y_proba.shape[1] == 2:
                    metrics[f"{prefix}_roc_auc"] = float(
                        roc_auc_score(y_true, y_proba[:, 1])
                    )
                elif y_proba.ndim == 2:
                    metrics[f"{prefix}_roc_auc"] = float(
                        roc_auc_score(
                            y_true,
                            y_proba,
                            multi_class="ovr",
                            average="weighted",
                        )
                    )
            except Exception:
                pass

        return metrics

    def _create_visualizations(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray],
        prefix: str,
    ) -> Dict[str, str]:
        """Generate and save evaluation plots."""
        viz: Dict[str, str] = {}

        # Confusion matrix
        try:
            fig, ax = plt.subplots(figsize=(6, 5))
            cm = confusion_matrix(y_true, y_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm)
            disp.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(f"Confusion Matrix ({prefix})")
            cm_path = self.reports_path / f"{prefix}_confusion_matrix.png"
            fig.tight_layout()
            fig.savefig(cm_path, dpi=120)
            plt.close(fig)
            viz["confusion_matrix"] = str(cm_path)
        except Exception as e:
            print(f"Could not create confusion matrix: {e}")

        # ROC curve (binary)
        if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] == 2:
            try:
                fig, ax = plt.subplots(figsize=(6, 5))
                RocCurveDisplay.from_predictions(
                    y_true, y_proba[:, 1], ax=ax
                )
                ax.set_title(f"ROC Curve ({prefix})")
                roc_path = self.reports_path / f"{prefix}_roc_curve.png"
                fig.tight_layout()
                fig.savefig(roc_path, dpi=120)
                plt.close(fig)
                viz["roc_curve"] = str(roc_path)
            except Exception as e:
                print(f"Could not create ROC curve: {e}")

            try:
                fig, ax = plt.subplots(figsize=(6, 5))
                PrecisionRecallDisplay.from_predictions(
                    y_true, y_proba[:, 1], ax=ax
                )
                ax.set_title(f"Precision-Recall Curve ({prefix})")
                pr_path = self.reports_path / f"{prefix}_pr_curve.png"
                fig.tight_layout()
                fig.savefig(pr_path, dpi=120)
                plt.close(fig)
                viz["pr_curve"] = str(pr_path)
            except Exception as e:
                print(f"Could not create PR curve: {e}")

        # Prediction distribution
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] == 2:
                ax.hist(y_proba[:, 1], bins=30, alpha=0.7, edgecolor="black")
                ax.set_xlabel("Predicted probability (positive class)")
            else:
                ax.hist(y_pred, bins=min(20, len(np.unique(y_pred))), alpha=0.7, edgecolor="black")
                ax.set_xlabel("Predicted label")
            ax.set_ylabel("Count")
            ax.set_title(f"Prediction Distribution ({prefix})")
            dist_path = self.reports_path / f"{prefix}_prediction_distribution.png"
            fig.tight_layout()
            fig.savefig(dist_path, dpi=120)
            plt.close(fig)
            viz["prediction_distribution"] = str(dist_path)
        except Exception as e:
            print(f"Could not create prediction distribution: {e}")

        return viz

    def log_to_mlflow(
        self, results: Dict[str, Any], run_id: Optional[str] = None
    ) -> None:
        """Log metrics and visualization artifacts to an MLflow run."""
        metrics = results.get("metrics", {})
        visualizations = results.get("visualizations", {})

        if run_id:
            with mlflow.start_run(run_id=run_id):
                for name, value in metrics.items():
                    mlflow.log_metric(name, value)
                for name, path in visualizations.items():
                    if Path(path).exists():
                        mlflow.log_artifact(path, artifact_path="evaluation")
        else:
            for name, value in metrics.items():
                mlflow.log_metric(name, value)
            for name, path in visualizations.items():
                if Path(path).exists():
                    mlflow.log_artifact(path, artifact_path="evaluation")
