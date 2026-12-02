"""
Airflow DAG for automated ML model retraining pipeline.
Task logic lives in src.pipeline.tasks (usable without Airflow).
"""
from datetime import datetime, timedelta
from typing import Dict, Any

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

from src.config import load_config
from src.pipeline.tasks import (
    task_check_data_availability,
    task_validate_data,
    task_detect_drift,
    task_check_performance,
    task_decide_retrain,
    task_retrain_model,
    task_validate_model,
    task_deploy_model,
    task_notify,
)


def get_dag_config() -> Dict[str, Any]:
    config = load_config("configs/config.yaml")
    default_args = {
        **config.airflow.default_args,
        "start_date": datetime.fromisoformat(config.airflow.start_date),
    }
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


def create_dag() -> DAG:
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

        check_data = PythonOperator(
            task_id="check_data_availability",
            python_callable=task_check_data_availability,
        )
        validate_data = PythonOperator(
            task_id="validate_data",
            python_callable=task_validate_data,
        )
        detect_drift = PythonOperator(
            task_id="detect_drift",
            python_callable=task_detect_drift,
        )
        check_performance = PythonOperator(
            task_id="check_performance",
            python_callable=task_check_performance,
        )
        decide_retrain = BranchPythonOperator(
            task_id="decide_retrain",
            python_callable=task_decide_retrain,
        )
        retrain_model = PythonOperator(
            task_id="retrain_model",
            python_callable=task_retrain_model,
        )
        validate_model = PythonOperator(
            task_id="validate_model",
            python_callable=task_validate_model,
        )
        deploy_model = PythonOperator(
            task_id="deploy_model",
            python_callable=task_deploy_model,
        )
        notify = PythonOperator(
            task_id="notify",
            python_callable=task_notify,
            trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
        )
        skip_retrain = EmptyOperator(task_id="skip_retrain")
        skip_notify = PythonOperator(
            task_id="skip_notify",
            python_callable=lambda **ctx: {"skipped": True},
        )

        check_data >> validate_data >> [detect_drift, check_performance] >> decide_retrain
        decide_retrain >> [retrain_model, skip_retrain]
        retrain_model >> validate_model >> deploy_model >> notify
        skip_retrain >> skip_notify >> notify

    return dag


dag = create_dag()
