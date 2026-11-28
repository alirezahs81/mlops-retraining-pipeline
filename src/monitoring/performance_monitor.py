"""
Model performance monitoring module.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import json
from datetime import datetime
from dataclasses import dataclass, asdict
from collections import deque
import mlflow

from src.config import get_settings


@dataclass
class PerformanceSnapshot:
    """Single performance measurement snapshot."""
    timestamp: str
    model_version: str
    run_id: str
    metrics: Dict[str, float]
    data_size: int
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class PerformanceMonitor:
    """Monitors model performance over time and detects degradation."""

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.monitoring_config = self.config.monitoring
        self.retraining_config = self.config.retraining
        self.mlflow_config = self.config.mlflow

        self.snapshots: List[PerformanceSnapshot] = []
        self.history_path = Path(self.monitoring_config.history_path)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

        self._load_history()

    def _load_history(self) -> None:
        """Load performance history from disk."""
        if self.history_path.exists():
            with open(self.history_path, "r") as f:
                data = json.load(f)
                self.snapshots = [PerformanceSnapshot(**s) for s in data]

    def _save_history(self) -> None:
        """Save performance history to disk."""
        with open(self.history_path, "w") as f:
            json.dump([asdict(s) for s in self.snapshots], f, indent=2)

    def log_performance(
        self,
        model_version: str,
        run_id: str,
        metrics: Dict[str, float],
        data_size: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PerformanceSnapshot:
        """Log a new performance snapshot."""
        snapshot = PerformanceSnapshot(
            timestamp=datetime.utcnow().isoformat(),
            model_version=model_version,
            run_id=run_id,
            metrics=metrics,
            data_size=data_size,
            metadata=metadata or {},
        )

        self.snapshots.append(snapshot)
        self._save_history()

        # Log to MLflow
        self._log_to_mlflow(snapshot)

        print(f"Performance logged: {model_version} - F1: {metrics.get('f1', 0):.4f}")
        return snapshot

    def _log_to_mlflow(self, snapshot: PerformanceSnapshot) -> None:
        """Log performance to MLflow."""
        try:
            mlflow.set_tracking_uri(self.mlflow_config.tracking_uri)
            with mlflow.start_run(run_id=snapshot.run_id):
                mlflow.log_metrics({f"monitoring/{k}": v for k, v in snapshot.metrics.items()})
                mlflow.log_param("monitoring/model_version", snapshot.model_version)
                mlflow.log_param("monitoring/data_size", snapshot.data_size)
        except Exception as e:
            print(f"Warning: Could not log to MLflow: {e}")

    def get_latest_performance(self, model_version: Optional[str] = None) -> Optional[PerformanceSnapshot]:
        """Get latest performance snapshot."""
        if model_version:
            filtered = [s for s in self.snapshots if s.model_version == model_version]
        else:
            filtered = self.snapshots

        if not filtered:
            return None
        return max(filtered, key=lambda s: s.timestamp)

    def get_performance_history(
        self, model_version: Optional[str] = None, limit: Optional[int] = None
    ) -> List[PerformanceSnapshot]:
        """Get performance history."""
        if model_version:
            filtered = [s for s in self.snapshots if s.model_version == model_version]
        else:
            filtered = self.snapshots

        filtered = sorted(filtered, key=lambda s: s.timestamp, reverse=True)
        if limit:
            filtered = filtered[:limit]
        return filtered

    def detect_performance_drop(
        self,
        metric: str = "f1",
        threshold: float = 0.05,
        model_version: Optional[str] = None,
        baseline_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Detect if model performance has dropped significantly.

        Args:
            metric: Metric to monitor (e.g., 'f1', 'accuracy', 'roc_auc')
            threshold: Relative drop threshold (e.g., 0.05 = 5% drop)
            model_version: Current model version to check
            baseline_version: Baseline version to compare against (default: best historical)

        Returns:
            Dictionary with drop detection results
        """
        current = self.get_latest_performance(model_version)
        if not current:
            return {"drop_detected": False, "reason": "No current performance data"}

        current_value = current.metrics.get(metric)
        if current_value is None:
            return {"drop_detected": False, "reason": f"Metric '{metric}' not found"}

        # Get baseline
        if baseline_version:
            baseline_snapshots = [s for s in self.snapshots if s.model_version == baseline_version]
            baseline = max(baseline_snapshots, key=lambda s: s.timestamp) if baseline_snapshots else None
        else:
            # Use best historical performance as baseline
            all_snapshots = [s for s in self.snapshots if s.model_version != current.model_version]
            if not all_snapshots:
                return {"drop_detected": False, "reason": "No baseline data"}
            baseline = max(all_snapshots, key=lambda s: s.metrics.get(metric, 0))

        if not baseline:
            return {"drop_detected": False, "reason": "No baseline found"}

        baseline_value = baseline.metrics.get(metric)
        if baseline_value is None:
            return {"drop_detected": False, "reason": f"Metric '{metric}' not found in baseline"}

        # Calculate relative drop
        if baseline_value == 0:
            relative_drop = 0
        else:
            relative_drop = (baseline_value - current_value) / baseline_value

        drop_detected = relative_drop > threshold

        return {
            "drop_detected": drop_detected,
            "metric": metric,
            "current_value": current_value,
            "baseline_value": baseline_value,
            "relative_drop": relative_drop,
            "threshold": threshold,
            "current_version": current.model_version,
            "baseline_version": baseline.model_version,
            "reason": f"Performance dropped {relative_drop:.2%} (threshold: {threshold:.2%})" if drop_detected else "Performance stable",
        }

    def get_performance_trends(
        self, metric: str = "f1", model_version: Optional[str] = None, window: int = 10
    ) -> Dict[str, Any]:
        """Get performance trends over time."""
        history = self.get_performance_history(model_version, limit=window)

        if len(history) < 2:
            return {"trend": "insufficient_data", "slope": 0.0}

        # History is newest-first; a trend needs chronological order
        history = history[::-1]

        values = [s.metrics.get(metric, 0) for s in history]
        timestamps = [s.timestamp for s in history]

        # Simple linear trend
        x = np.arange(len(values))
        slope = np.polyfit(x, values, 1)[0] if len(values) > 1 else 0

        trend = "improving" if slope > 0.001 else "declining" if slope < -0.001 else "stable"

        return {
            "trend": trend,
            "slope": float(slope),
            "values": values,
            "timestamps": timestamps,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    def should_retrain(self, check_config: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        """
        Determine if retraining should be triggered based on performance.

        Returns:
            Tuple of (should_retrain, reason)
        """
        check_config = check_config or {}

        # Get performance drop triggers from config
        triggers = self.retraining_config.triggers
        performance_triggers = [t for t in triggers if t.type == "performance_drop"]

        if not performance_triggers:
            return False, "No performance drop triggers configured"

        reasons = []
        for trigger in performance_triggers:
            config = trigger.config
            metric = config.get("metric", "f1")
            threshold = config.get("threshold", 0.05)

            result = self.detect_performance_drop(metric=metric, threshold=threshold)
            if result["drop_detected"]:
                reasons.append(f"{metric} dropped {result['relative_drop']:.2%} (threshold: {threshold:.2%})")

        should_retrain = len(reasons) > 0
        reason = "; ".join(reasons) if reasons else "Performance stable"

        return should_retrain, reason

    def generate_monitoring_report(self) -> str:
        """Generate monitoring report."""
        lines = [
            "=" * 60,
            "PERFORMANCE MONITORING REPORT",
            "=" * 60,
            f"Total Snapshots: {len(self.snapshots)}",
            f"Models Tracked: {len(set(s.model_version for s in self.snapshots))}",
            "-" * 60,
        ]

        # Latest performance per model
        models = set(s.model_version for s in self.snapshots)
        for model in sorted(models):
            latest = self.get_latest_performance(model)
            if latest:
                lines.append(f"\nModel: {model} (v{latest.model_version})")
                lines.append(f"  Last Updated: {latest.timestamp}")
                lines.append(f"  Data Size: {latest.data_size}")
                for metric, value in latest.metrics.items():
                    lines.append(f"  {metric}: {value:.4f}")

                # Trend
                trend = self.get_performance_trends("f1", model)
                lines.append(f"  Trend: {trend['trend']} (slope: {trend['slope']:.6f})")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)