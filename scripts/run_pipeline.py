#!/usr/bin/env python3
"""
Run the retraining pipeline tasks locally without Airflow.

Usage:
  python scripts/run_pipeline.py
  python scripts/run_pipeline.py --force-retrain
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

# Project root on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeTI:
    """Minimal XCom stand-in for task functions."""

    def __init__(self):
        self._store = {}

    def xcom_push(self, key=None, value=None, task_ids=None, **kwargs):
        if task_ids and key:
            self._store[(task_ids, key)] = value
        elif key:
            self._store[("__current__", key)] = value

    def xcom_pull(self, task_ids=None, key=None, **kwargs):
        if key and task_ids:
            # Prefer task-specific key, then return-value of that task
            if (task_ids, key) in self._store:
                return self._store[(task_ids, key)]
            if key == "return_value":
                return self._store.get((task_ids, "return_value"))
            return self._store.get((task_ids, key))
        if task_ids and key is None:
            return self._store.get((task_ids, "return_value"))
        if key:
            return self._store.get(("__current__", key))
        return None

    def set_return(self, task_id, value):
        self._store[(task_id, "return_value")] = value


def run(force_retrain: bool = False) -> None:
    # Import task callables (does not require Airflow scheduler)
    from src.pipeline import dag as dag_module

    ti = FakeTI()
    dag_run = SimpleNamespace(conf={"force_retrain": force_retrain, "manual_trigger": force_retrain})
    ctx = {"ti": ti, "dag_run": dag_run}

    steps = [
        ("check_data_availability", dag_module.task_check_data_availability),
        ("validate_data", dag_module.task_validate_data),
        ("detect_drift", dag_module.task_detect_drift),
        ("check_performance", dag_module.task_check_performance),
    ]

    print("=" * 60)
    print("LOCAL PIPELINE RUN")
    print("=" * 60)

    for task_id, fn in steps:
        print(f"\n>>> {task_id}")
        # Drift/perf don't need prior returns except validate needs data check
        result = fn(**ctx)
        ti.set_return(task_id, result)
        print(f"    OK: {result}")

    print("\n>>> decide_retrain")
    branch = dag_module.task_decide_retrain(**ctx)
    print(f"    branch -> {branch}")

    if branch == "retrain_model":
        for task_id, fn in [
            ("retrain_model", dag_module.task_retrain_model),
            ("validate_model", dag_module.task_validate_model),
            ("deploy_model", dag_module.task_deploy_model),
        ]:
            print(f"\n>>> {task_id}")
            result = fn(**ctx)
            ti.set_return(task_id, result)
            print(f"    OK: {result}")
    else:
        print("\n>>> skip_retrain")

    print("\n>>> notify")
    print("   ", dag_module.task_notify(**ctx))

    print("\n" + "=" * 60)
    print("PIPELINE FINISHED")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Run MLOps retraining pipeline locally")
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force the retrain branch even without drift/performance signals",
    )
    args = parser.parse_args()
    run(force_retrain=args.force_retrain)


if __name__ == "__main__":
    main()
