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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeTI:
    def __init__(self):
        self._store = {}

    def xcom_push(self, key=None, value=None, task_ids=None, **kwargs):
        tid = task_ids or "__current__"
        if key is not None:
            self._store[(tid, key)] = value

    def xcom_pull(self, task_ids=None, key=None, **kwargs):
        if task_ids and key:
            return self._store.get((task_ids, key))
        if task_ids and key is None:
            return self._store.get((task_ids, "return_value"))
        if key:
            return self._store.get(("__current__", key))
        return None

    def set_return(self, task_id, value):
        self._store[(task_id, "return_value")] = value


def run(force_retrain: bool = False) -> None:
    from src.pipeline import tasks

    ti = FakeTI()
    dag_run = SimpleNamespace(
        conf={"force_retrain": force_retrain, "manual_trigger": force_retrain}
    )
    ctx = {"ti": ti, "dag_run": dag_run}

    print("=" * 60)
    print("LOCAL PIPELINE RUN")
    print("=" * 60)

    for task_id, fn in [
        ("check_data_availability", tasks.task_check_data_availability),
        ("validate_data", tasks.task_validate_data),
        ("detect_drift", tasks.task_detect_drift),
        ("check_performance", tasks.task_check_performance),
    ]:
        print(f"\n>>> {task_id}")
        result = fn(**ctx)
        ti.set_return(task_id, result)
        print(f"    OK")

    print("\n>>> decide_retrain")
    branch = tasks.task_decide_retrain(**ctx)
    print(f"    branch -> {branch}")

    if branch == "retrain_model":
        for task_id, fn in [
            ("retrain_model", tasks.task_retrain_model),
            ("validate_model", tasks.task_validate_model),
            ("deploy_model", tasks.task_deploy_model),
        ]:
            print(f"\n>>> {task_id}")
            result = fn(**ctx)
            ti.set_return(task_id, result)
            print(f"    OK")
    else:
        print("\n>>> skip_retrain")

    print("\n>>> notify")
    print("   ", tasks.task_notify(**ctx))
    print("\n" + "=" * 60)
    print("PIPELINE FINISHED")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args()
    run(force_retrain=args.force_retrain)


if __name__ == "__main__":
    main()
