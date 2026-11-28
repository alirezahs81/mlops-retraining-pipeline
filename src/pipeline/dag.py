"""
Airflow DAG for automated ML model retraining pipeline.
"""
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import json

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.bash import BashOperator
from airflow.utils.trigger_rule import TriggerRule
from airflow.models import Variable

from src.config import load_config


def get_dag_config() -> Dict[str, Any]:
    """Load DAG configuration."""
    config = load_config("configs/config.yaml")
    default_args = {
        **config.airflow.default_args,
        "start_date": datetime.fromisoformat(config.airflow.start_date),
    }
    # Airflow expects a timedelta for retry_delay; config uses minutes
    retry_minutes = default_args.pop("retry_delay_minutes", None)
    if retry_minutes is not None:
        default_args["retry_delay"] = timedelta(minutes=retry_minutes)
    return {
        "dag_id": config.airflow.dag_id,
        "schedule_interval": config.airflow.schedule_interval,
        "start_date": datetime.fromisoformat(config.airflow.start_date),
        "catchup": config.airflow.catchup,
        "max_active_runs": config.airflow.max_active_runs,
        "default_args": default_args,
    }
    }


# Default configuration (can be overridden by Airflow Variables)
DEFAULT_CONFIG = {
    "dataset_name": "credit-g",
    "drift_threshold": 0.3,
    "performance_threshold": 0.05,
    "min_training_samples": 1000,
    "enable_drift_detection": True,
    "enable_performance_monitoring": True,
    "auto_promote_to_production": False,
    "notification_webhook": "",
}


def load_pipeline_config() -> Dict[str, Any]:
    """Load pipeline configuration from Airflow Variables or defaults."""
    config = DEFAULT_CONFIG.copy()
    try:
        # Try to load from Airflow Variables
        for key in DEFAULT_CONFIG:
            var_value = Variable.get(f"mlops_{key}", default_var=None)
            if var_value is not None:
                # Try to parse as JSON, fallback to string
                try:
                    config[key] = json.loads(var_value)
                except json.JSONDecodeError:
                    config[key] = var_value
    except Exception:
        pass
    return config


# Task Functions
def task_check_data_availability(**context) -> Dict[str, Any]:
    """Check if new data is available for training."""
    from src.data.ingestion import DataIngestion

    config = load_pipeline_config()
    ingestion = DataIngestion()

    # In production, check database, S3, API, etc.
    # For demo, we'll generate sample data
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
    """Validate data quality."""
    from src.data.ingestion import DataIngestion
    from src.data.validation import DataValidator

    config = load_pipeline_config()
    ti = context["ti"]

    # Get data info from previous task
    data_info = ti.xcom_pull(task_ids="check_data_availability")
    if not data_info or not data_info.get("data_available"):
        raise ValueError("No data available for validation")

    # Load data
    ingestion = DataIngestion()
    df = ingestion.fetch_sample_data(data_info["dataset_name"])

    # Validate
    validator = DataValidator()
    validator.validate(df)
    summary = validator.get_summary()

    if summary["overall_status"] == "FAILED":
        raise ValueError(f"Data validation failed: {summary}")

    result = {
        "validation_passed": True,
        "summary": summary,
        "data_size": len(df),
    }

    print(f"Validation: {result}")
    return result


def task_detect_drift(**context) -> Dict[str, Any]:
    """Detect data drift."""
    from src.data.ingestion import DataIngestion
    from src.monitoring.drift_detector import DriftDetector

    config = load_pipeline_config()
    ti = context["ti"]

    if not config["enable_drift_detection"]:
        return {"drift_detected": False, "skipped": True, "reason": "Drift detection disabled"}

    # Load reference (training) data
    ingestion = DataIngestion()
    try:
        X_train, X_test, y_train, y_test = ingestion.load_processed_data("train")
        train_df = X_train.copy()
        train_df["target"] = y_train
    except FileNotFoundError:
        print("No reference data found, skipping drift detection")
        return {"drift_detected": False, "skipped": True, "reason": "No reference data"}

    # Load current data (new data)
    df = ingestion.fetch_sample_data(config["dataset_name"])
    current_df = df.copy()

    # Detect drift
    detector = DriftDetector()
    detector.set_reference_data(train_df)
    detector.set_current_data(current_df)

    drift_results = detector.detect_data_drift()
    should_retrain, reason = detector.should_retrain(drift_results)

    result = {
        "drift_detected": drift_results["drift_detected"],
        "should_retrain": should_retrain,
        "reason": reason,
        "drift_share": drift_results["drift_share"],
        "drift_details": drift_results,
    }

    print(f"Drift detection: {result}")
    return result


def task_check_performance(**context) -> Dict[str, Any]:
    """Check model performance degradation."""
    from src.monitoring.performance_monitor import PerformanceMonitor

    config = load_pipeline_config()
    ti = context["ti"]

    if not config["enable_performance_monitoring"]:
        return {"performance_drop": False, "skipped": True, "reason": "Performance monitoring disabled"}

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
    """Decide whether to retrain based on drift and performance checks."""
    ti = context["ti"]

    drift_result = ti.xcom_pull(task_ids="detect_drift") or {}
    perf_result = ti.xcom_pull(task_ids="check_performance") or {}

    drift_retrain = drift_result.get("should_retrain", False)
    perf_retrain = perf_result.get("should_retrain", False)

    # Also check manual trigger
    manual_trigger = context.get("dag_run", {}).conf.get("manual_trigger", False)

    should_retrain = drift_retrain or perf_retrain or manual_trigger

    if should_retrain:
        reasons = []
        if drift_retrain:
            reasons.append(f"Drift: {drift_result.get('reason', 'N/A')}")
        if perf_retrain:
            reasons.append(f"Performance: {perf_result.get('reason', 'N/A')}")
        if manual_trigger:
            reasons.append("Manual trigger")

        context["ti"].xcom_push(key="retrain_reason", value="; ".join(reasons))
        print(f"Retraining triggered: {'; '.join(reasons)}")
        return "retrain_model"
    else:
        print("No retraining needed")
        return "skip_retrain"


def task_retrain_model(**context) -> Dict[str, Any]:
    """Retrain the model."""
    from src.data.ingestion import DataIngestion
    from src.features.engineering import FeatureEngineer
    from src.models.trainer import ModelTrainer
    from src.models.evaluator import ModelEvaluator
    from src.models.registry import ModelRegistry
    from src.monitoring.performance_monitor import PerformanceMonitor

    config = load_pipeline_config()
    ti = context["ti"]
    retrain_reason = ti.xcom_pull(key="retrain_reason", task_ids="decide_retrain")

    print(f"Starting retraining. Reason: {retrain_reason}")

    # Load data
    ingestion = DataIngestion()
    X_train, X_test, y_train, y_test = ingestion.run_ingestion_pipeline(config["dataset_name"])

    # Train model
    trainer = ModelTrainer()
    train_results = trainer.train(
        X_train, y_train, X_test, y_test,
        run_name=f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )

    # Evaluate model
    evaluator = ModelEvaluator()
    eval_results = evaluator.evaluate(
        train_results["model"],
        train_results["feature_engineer"],
        X_test, y_test,
        prefix="test",
    )
    evaluator.log_to_mlflow(eval_results, train_results["run_id"])

    # Register model
    registry = ModelRegistry()
    version = registry.register_model(train_results["run_id"])

    # Transition to Staging
    registry.transition_stage(
        registry.mlflow_config.registered_model_name,
        version,
        "Staging",
    )

    # Log performance
    monitor = PerformanceMonitor()
    monitor.log_performance(
        model_version=str(version),
        run_id=train_results["run_id"],
        metrics=eval_results["metrics"],
        data_size=len(X_train),
        metadata={"retrain_reason": retrain_reason},
    )

    # Auto-promote to production if configured
    if config["auto_promote_to_production"]:
        registry.promote_to_production()

    result = {
        "success": True,
        "run_id": train_results["run_id"],
        "model_version": version,
        "metrics": eval_results["metrics"],
        "retrain_reason": retrain_reason,
    }

    print(f"Retraining completed: {result}")
    return result


def task_validate_model(**context) -> Dict[str, Any]:
    """Validate the newly trained model."""
    from src.models.registry import ModelRegistry
    from src.models.evaluator import ModelEvaluator
    from src.data.ingestion import DataIngestion

    ti = context["ti"]
    retrain_result = ti.xcom_pull(task_ids="retrain_model")

    if not retrain_result or not retrain_result.get("success"):
        raise ValueError("Retraining failed, cannot validate")

    # Load test data
    ingestion = DataIngestion()
    X_train, X_test, y_train, y_test = ingestion.load_processed_data("train")

    # Load model from registry
    registry = ModelRegistry()
    model = registry.load_production_model()  # Loads from Staging if not in Production

    # For now, use the newly trained model directly
    # In production, you'd load from registry
    trainer = ModelTrainer()
    trainer.load_model(retrain_result["run_id"])

    # Evaluate
    evaluator = ModelEvaluator()
    eval_results = evaluator.evaluate(
        trainer.model,
        trainer.feature_engineer,
        X_test, y_test,
        prefix="validation",
    )

    # Check minimum performance thresholds
    min_f1 = 0.7  # Configurable threshold
    test_f1 = eval_results["metrics"].get("validation_f1_weighted", 0)

    if test_f1 < min_f1:
        raise ValueError(f"Model validation failed: F1={test_f1:.4f} < {min_f1}")

    result = {
        "validation_passed": True,
        "metrics": eval_results["metrics"],
    }

    print(f"Model validation: {result}")
    return result


def task_deploy_model(**context) -> Dict[str, Any]:
    """Deploy model to serving infrastructure."""
    config = load_pipeline_config()
    ti = context["ti"]

    retrain_result = ti.xcom_pull(task_ids="retrain_model")
    validate_result = ti.xcom_pull(task_ids="validate_model")

    if not validate_result or not validate_result.get("validation_passed"):
        raise ValueError("Model validation failed, skipping deployment")

    # In production, this would:
    # 1. Build Docker image with new model
    # 2. Push to container registry
    # 3. Deploy to Kubernetes/ECS/Cloud Run
    # 4. Run smoke tests
    # 5. Switch traffic

    print("Deploying model...")
    print(f"Model version: {retrain_result.get('model_version')}")
    print(f"Run ID: {retrain_result.get('run_id')}")

    # For demo, just simulate deployment
    result = {
        "deployed": True,
        "model_version": retrain_result.get("model_version"),
        "deployment_time": datetime.now().isoformat(),
        "endpoint": "http://localhost:8000",  # Local FastAPI endpoint
    }

    print(f"Deployment: {result}")
    return result


def task_notify(**context) -> Dict[str, Any]:
    """Send notifications about pipeline status."""
    config = load_pipeline_config()
    ti = context["ti"]

    # Get results from all tasks
    drift_result = ti.xcom_pull(task_ids="detect_drift") or {}
    perf_result = ti.xcom_pull(task_ids="check_performance") or {}
    retrain_result = ti.xcom_pull(task_ids="retrain_model") or {}
    deploy_result = ti.xcom_pull(task_ids="deploy_model") or {}

    webhook = config.get("notification_webhook")
    if webhook:
        # Send to Slack, email, etc.
        import requests
        payload = {
            "text": f"MLOps Pipeline Completed",
            "blocks": [
                {"type": "section", "text": {"type": "mrkdwn", "text": "*MLOps Retraining Pipeline*"}},
                {"type": "section", "fields": [
                    {"type": "mrkdwn", "text": f"*Drift Detected:* {drift_result.get('drift_detected', 'N/A')}"},
                    {"type": "mrkdwn", "text": f"*Performance Drop:* {perf_result.get('performance_drop', 'N/A')}"},
                    {"type": "mrkdwn", "text": f"*Retrained:* {retrain_result.get('success', 'N/A')}"},
                    {"type": "mrkdwn", "text": f"*Deployed:* {deploy_result.get('deployed', 'N/A')}"},
                ]},
            ],
        }
        try:
            requests.post(webhook, json=payload, timeout=10)
        except Exception as e:
            print(f"Notification failed: {e}")

    return {"notified": bool(webhook)}


def create_dag() -> DAG:
    """Create and return the Airflow DAG."""
    dag_config = get_dag_config()

    with DAG(
        dag_id=dag_config["dag_id"],
        schedule_interval=dag_config["schedule_interval"],
        start_date=dag_config["start_date"],
        catchup=dag_config["catchup"],
        max_active_runs=dag_config["max_active_runs"],
        default_args=dag_config["default_args"],
        tags=["mlops", "retraining", "ml"],
        description="Automated ML Model Retraining Pipeline",
    ) as dag:

        # Task: Check data availability
        check_data = PythonOperator(
            task_id="check_data_availability",
            python_callable=task_check_data_availability,
        )

        # Task: Validate data
        validate_data = PythonOperator(
            task_id="validate_data",
            python_callable=task_validate_data,
        )

        # Task: Detect drift
        detect_drift = PythonOperator(
            task_id="detect_drift",
            python_callable=task_detect_drift,
        )

        # Task: Check performance
        check_performance = PythonOperator(
            task_id="check_performance",
            python_callable=task_check_performance,
        )

        # Task: Decide whether to retrain
        decide_retrain = BranchPythonOperator(
            task_id="decide_retrain",
            python_callable=task_decide_retrain,
        )

        # Task: Retrain model
        retrain_model = PythonOperator(
            task_id="retrain_model",
            python_callable=task_retrain_model,
        )

        # Task: Validate model
        validate_model = PythonOperator(
            task_id="validate_model",
            python_callable=task_validate_model,
        )

        # Task: Deploy model
        deploy_model = PythonOperator(
            task_id="deploy_model",
            python_callable=task_deploy_model,
        )

        # Task: Notify
        notify = PythonOperator(
            task_id="notify",
            python_callable=task_notify,
            trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
        )

        # Task: Skip retrain path
        skip_retrain = EmptyOperator(task_id="skip_retrain")
        skip_notify = PythonOperator(
            task_id="skip_notify",
            python_callable=lambda **ctx: {"skipped": True},
        )

        # Define dependencies
        check_data >> validate_data >> [detect_drift, check_performance] >> decide_retrain
        decide_retrain >> [retrain_model, skip_retrain]
        retrain_model >> validate_model >> deploy_model >> notify
        skip_retrain >> skip_notify >> notify

    return dag


# Create DAG instance for Airflow
dag = create_dag()