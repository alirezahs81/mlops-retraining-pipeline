"""
Pipeline task callables shared by Airflow DAG and local runner.
No hard Airflow dependency (Variable import is optional).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict
import json
import os

DEFAULT_CONFIG = {
    "dataset_name": "credit-g",
    "drift_threshold": 0.3,
    "performance_threshold": 0.05,
    "min_training_samples": 100,
    "enable_drift_detection": True,
    "enable_performance_monitoring": True,
    "auto_promote_to_production": False,
    "notification_webhook": "",
    "min_f1_for_validation": 0.5,
    # Serving endpoint used by deploy to hot-reload the model
    "serving_base_url": os.environ.get("SERVING_BASE_URL", "http://localhost:8000"),
    "reload_timeout_seconds": 10,
}


def load_pipeline_config() -> Dict[str, Any]:
    """Load pipeline config; optionally overlay Airflow Variables when available."""
    config = DEFAULT_CONFIG.copy()
    try:
        from airflow.models import Variable  # type: ignore

        for key in DEFAULT_CONFIG:
            var_value = Variable.get(f"mlops_{key}", default_var=None)
            if var_value is not None:
                try:
                    config[key] = json.loads(var_value)
                except (json.JSONDecodeError, TypeError):
                    config[key] = var_value
    except Exception:
        pass
    return config


def task_check_data_availability(**context) -> Dict[str, Any]:
    from src.data.ingestion import DataIngestion

    config = load_pipeline_config()
    ingestion = DataIngestion()
    print("Checking data availability...")
    df = ingestion.fetch_sample_data(config["dataset_name"])
    result = {
        "data_available": len(df) >= config["min_training_samples"],
        "data_size": len(df),
        "dataset_name": config["dataset_name"],
    }
    print(f"Data check: {result}")
    return result


def task_validate_data(**context) -> Dict[str, Any]:
    from src.data.ingestion import DataIngestion
    from src.data.validation import DataValidator

    ti = context["ti"]
    data_info = ti.xcom_pull(task_ids="check_data_availability")
    if not data_info or not data_info.get("data_available"):
        raise ValueError("No data available for validation")

    ingestion = DataIngestion()
    df = ingestion.fetch_sample_data(data_info["dataset_name"])
    validator = DataValidator()
    validator.validate(df)
    summary = validator.get_summary()
    if summary["overall_status"] == "FAILED":
        raise ValueError(f"Data validation failed: {summary}")

    result = {"validation_passed": True, "summary": summary, "data_size": len(df)}
    print(f"Validation: {result}")
    return result


def task_detect_drift(**context) -> Dict[str, Any]:
    from src.data.ingestion import DataIngestion
    from src.monitoring.drift_detector import DriftDetector

    config = load_pipeline_config()
    if not config["enable_drift_detection"]:
        return {
            "drift_detected": False,
            "should_retrain": False,
            "skipped": True,
            "reason": "Drift detection disabled",
        }

    ingestion = DataIngestion()
    try:
        X_train, _, y_train, _ = ingestion.load_processed_data("train")
        train_df = X_train.copy()
        train_df["target"] = y_train
    except Exception:
        print("No reference data found, skipping drift detection")
        return {
            "drift_detected": False,
            "should_retrain": False,
            "skipped": True,
            "reason": "No reference data",
        }

    df = ingestion.fetch_sample_data(config["dataset_name"])
    detector = DriftDetector()
    detector.set_reference_data(train_df)
    detector.set_current_data(df)
    drift_results = detector.detect_data_drift()
    should_retrain, reason = detector.should_retrain(drift_results)
    result = {
        "drift_detected": drift_results.get("drift_detected", False),
        "should_retrain": should_retrain,
        "reason": reason,
        "drift_share": drift_results.get("drift_share", 0.0),
    }
    print(f"Drift detection: {result}")
    return result


def task_check_performance(**context) -> Dict[str, Any]:
    from src.monitoring.performance_monitor import PerformanceMonitor

    config = load_pipeline_config()
    if not config["enable_performance_monitoring"]:
        return {
            "performance_drop": False,
            "should_retrain": False,
            "skipped": True,
            "reason": "Performance monitoring disabled",
        }

    monitor = PerformanceMonitor()
    should_retrain, reason = monitor.should_retrain()
    result = {
        "performance_drop": should_retrain,
        "should_retrain": should_retrain,
        "reason": reason,
    }
    print(f"Performance check: {result}")
    return result


def task_decide_retrain(**context) -> str:
    ti = context["ti"]
    drift_result = ti.xcom_pull(task_ids="detect_drift") or {}
    perf_result = ti.xcom_pull(task_ids="check_performance") or {}

    dag_run = context.get("dag_run")
    conf = getattr(dag_run, "conf", None) or {}
    manual_trigger = bool(conf.get("manual_trigger") or conf.get("force_retrain"))

    drift_retrain = bool(drift_result.get("should_retrain"))
    perf_retrain = bool(perf_result.get("should_retrain"))
    bootstrap = bool(drift_result.get("skipped")) and not perf_retrain
    should_retrain = drift_retrain or perf_retrain or manual_trigger or bootstrap

    if should_retrain:
        reasons = []
        if drift_retrain:
            reasons.append(f"Drift: {drift_result.get('reason', 'N/A')}")
        if perf_retrain:
            reasons.append(f"Performance: {perf_result.get('reason', 'N/A')}")
        if manual_trigger:
            reasons.append("Manual / force_retrain")
        if bootstrap and not (drift_retrain or perf_retrain or manual_trigger):
            reasons.append("Bootstrap: no reference model/data")
        ti.xcom_push(key="retrain_reason", value="; ".join(reasons))
        print(f"Retraining triggered: {'; '.join(reasons)}")
        return "retrain_model"

    print("No retraining needed")
    return "skip_retrain"


def task_retrain_model(**context) -> Dict[str, Any]:
    from src.data.ingestion import DataIngestion
    from src.models.trainer import ModelTrainer
    from src.models.evaluator import ModelEvaluator
    from src.models.registry import ModelRegistry
    from src.monitoring.performance_monitor import PerformanceMonitor

    config = load_pipeline_config()
    ti = context["ti"]
    retrain_reason = ti.xcom_pull(key="retrain_reason", task_ids="decide_retrain")
    print(f"Starting retraining. Reason: {retrain_reason}")

    ingestion = DataIngestion()
    X_train, X_test, y_train, y_test = ingestion.run_ingestion_pipeline(
        config["dataset_name"]
    )

    trainer = ModelTrainer()
    train_results = trainer.train(
        X_train,
        y_train,
        X_test,
        y_test,
        run_name=f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    evaluator = ModelEvaluator()
    eval_results = evaluator.evaluate(
        train_results["model"],
        train_results["feature_engineer"],
        X_test,
        y_test,
        prefix="test",
    )
    try:
        evaluator.log_to_mlflow(eval_results, train_results["run_id"])
    except Exception as e:
        print(f"Warning: could not log eval to MLflow: {e}")

    version = "local"
    try:
        registry = ModelRegistry()
        version = registry.register_model(train_results["run_id"])
        registry.transition_stage(
            registry.mlflow_config.registered_model_name, version, "Staging"
        )
        if config["auto_promote_to_production"]:
            registry.promote_to_production()
    except Exception as e:
        print(f"Warning: registry step skipped: {e}")

    try:
        monitor = PerformanceMonitor()
        monitor.log_performance(
            model_version=str(version),
            run_id=train_results["run_id"],
            metrics=eval_results["metrics"],
            data_size=len(X_train),
            metadata={"retrain_reason": retrain_reason},
        )
    except Exception as e:
        print(f"Warning: performance log skipped: {e}")

    result = {
        "success": True,
        "run_id": train_results["run_id"],
        "model_version": version,
        "metrics": eval_results["metrics"],
        "retrain_reason": retrain_reason,
        "artifact_path": train_results.get("metadata", {}).get("artifact_path"),
    }
    print(f"Retraining completed: {result}")
    return result


def task_validate_model(**context) -> Dict[str, Any]:
    from src.models.trainer import ModelTrainer
    from src.models.evaluator import ModelEvaluator
    from src.data.ingestion import DataIngestion

    config = load_pipeline_config()
    ti = context["ti"]
    retrain_result = ti.xcom_pull(task_ids="retrain_model")
    if not retrain_result or not retrain_result.get("success"):
        raise ValueError("Retraining failed, cannot validate")

    ingestion = DataIngestion()
    _, X_test, _, y_test = ingestion.load_processed_data("train")

    try:
        trainer = ModelTrainer()
        trainer.load_model(retrain_result["run_id"])
        model = trainer.model
        feature_engineer = trainer.feature_engineer
    except Exception:
        import joblib
        from src.config import get_settings

        payload = joblib.load(get_settings().serving.model_path)
        model = payload["model"]
        feature_engineer = payload["feature_engineer"]

    evaluator = ModelEvaluator()
    eval_results = evaluator.evaluate(
        model, feature_engineer, X_test, y_test, prefix="validation"
    )
    min_f1 = float(config.get("min_f1_for_validation", 0.5))
    test_f1 = eval_results["metrics"].get("validation_f1_weighted", 0)
    if test_f1 < min_f1:
        raise ValueError(f"Model validation failed: F1={test_f1:.4f} < {min_f1}")

    result = {"validation_passed": True, "metrics": eval_results["metrics"]}
    print(f"Model validation: {result}")
    return result


def _reload_serving_api(base_url: str, timeout: float = 10.0) -> Dict[str, Any]:
    """POST /model/reload on the serving API; non-fatal if API is down."""
    import urllib.error
    import urllib.request

    url = base_url.rstrip("/") + "/model/reload"
    req = urllib.request.Request(url, data=b"", method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return {
                "reload_ok": 200 <= resp.status < 300,
                "status_code": resp.status,
                "body": body,
            }
    except urllib.error.HTTPError as e:
        return {"reload_ok": False, "status_code": e.code, "error": str(e)}
    except Exception as e:
        return {"reload_ok": False, "status_code": None, "error": str(e)}


def task_deploy_model(**context) -> Dict[str, Any]:
    """Ensure artifacts exist and hot-reload the serving API when reachable."""
    from pathlib import Path
    from src.config import get_settings

    config = load_pipeline_config()
    ti = context["ti"]
    retrain_result = ti.xcom_pull(task_ids="retrain_model") or {}
    validate_result = ti.xcom_pull(task_ids="validate_model") or {}
    if not validate_result.get("validation_passed"):
        raise ValueError("Model validation failed, skipping deployment")

    settings = get_settings()
    model_path = Path(settings.serving.model_path)
    meta_path = model_path.parent / "metadata.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Serving artifact missing: {model_path}")

    base_url = config.get("serving_base_url") or f"http://localhost:{settings.serving.port}"
    timeout = float(config.get("reload_timeout_seconds", 10))

    reload_info = _reload_serving_api(base_url, timeout=timeout)
    if reload_info.get("reload_ok"):
        print(f"Serving API reloaded at {base_url}: {reload_info.get('body')}")
    else:
        print(
            f"Serving API reload skipped/failed at {base_url}: "
            f"{reload_info.get('error') or reload_info.get('status_code')} "
            f"(artifacts are on disk; start API or re-run make reload-api)"
        )

    result = {
        "deployed": True,
        "model_version": retrain_result.get("model_version"),
        "run_id": retrain_result.get("run_id"),
        "deployment_time": datetime.now().isoformat(),
        "endpoint": base_url,
        "model_path": str(model_path),
        "metadata_path": str(meta_path) if meta_path.exists() else None,
        "api_reloaded": bool(reload_info.get("reload_ok")),
        "reload": reload_info,
    }
    print(f"Deployment: {result}")
    return result


def task_notify(**context) -> Dict[str, Any]:
    config = load_pipeline_config()
    ti = context["ti"]
    drift_result = ti.xcom_pull(task_ids="detect_drift") or {}
    perf_result = ti.xcom_pull(task_ids="check_performance") or {}
    retrain_result = ti.xcom_pull(task_ids="retrain_model") or {}
    deploy_result = ti.xcom_pull(task_ids="deploy_model") or {}

    webhook = config.get("notification_webhook")
    if webhook:
        import requests

        payload = {
            "text": "MLOps Pipeline Completed",
            "fields": {
                "drift": drift_result.get("drift_detected"),
                "performance_drop": perf_result.get("performance_drop"),
                "retrained": retrain_result.get("success"),
                "deployed": deploy_result.get("deployed"),
                "api_reloaded": deploy_result.get("api_reloaded"),
            },
        }
        try:
            requests.post(webhook, json=payload, timeout=10)
        except Exception as e:
            print(f"Notification failed: {e}")
    return {"notified": bool(webhook)}
