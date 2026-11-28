#!/usr/bin/env python
"""
Manual pipeline execution script for testing and development.
Run the complete MLOps retraining pipeline locally.
"""
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.config import load_config
from src.data.ingestion import DataIngestion
from src.data.validation import DataValidator
from src.features.engineering import FeatureEngineer
from src.models.trainer import ModelTrainer
from src.models.evaluator import ModelEvaluator
from src.models.registry import ModelRegistry
from src.monitoring.drift_detector import DriftDetector
from src.monitoring.performance_monitor import PerformanceMonitor


def run_data_ingestion(config, dataset_name: str = "credit-g"):
    """Run data ingestion pipeline."""
    print("\n" + "=" * 60)
    print("STEP 1: Data Ingestion")
    print("=" * 60)

    ingestion = DataIngestion(config.data)
    X_train, X_test, y_train, y_test = ingestion.run_ingestion_pipeline(dataset_name)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def run_data_validation(config, X_train, y_train):
    """Run data validation."""
    print("\n" + "=" * 60)
    print("STEP 2: Data Validation")
    print("=" * 60)

    # Combine for validation
    train_df = X_train.copy()
    train_df[config.data.target_column] = y_train

    validator = DataValidator(config.data)
    validator.validate(train_df)
    validator.print_report()

    summary = validator.get_summary()
    if summary["overall_status"] == "FAILED":
        raise ValueError("Data validation failed!")

    return True


def run_feature_engineering(config, X_train, y_train, X_test):
    """Run feature engineering."""
    print("\n" + "=" * 60)
    print("STEP 3: Feature Engineering")
    print("=" * 60)

    fe = FeatureEngineer(config)
    X_train_transformed = fe.fit_transform(X_train, y_train)
    X_test_transformed = fe.transform(X_test)

    print(f"Train transformed: {X_train_transformed.shape}")
    print(f"Test transformed: {X_test_transformed.shape}")
    print(f"Features: {fe.get_feature_names()[:10]}...")

    return fe, X_train_transformed, X_test_transformed


def run_model_training(config, X_train, y_train, X_test, y_test, run_name: str = None):
    """Run model training."""
    print("\n" + "=" * 60)
    print("STEP 4: Model Training")
    print("=" * 60)

    trainer = ModelTrainer(config)
    results = trainer.train(
        X_train, y_train, X_test, y_test,
        run_name=run_name or "manual_training",
    )

    print(f"Run ID: {results['run_id']}")
    print(f"Train metrics: {results['train_metrics']}")
    print(f"Val metrics: {results['val_metrics']}")

    return trainer, results


def run_model_evaluation(config, trainer, X_test, y_test):
    """Run model evaluation."""
    print("\n" + "=" * 60)
    print("STEP 5: Model Evaluation")
    print("=" * 60)

    evaluator = ModelEvaluator(config)
    eval_results = evaluator.evaluate(
        trainer.model,
        trainer.feature_engineer,
        X_test, y_test,
        prefix="test",
    )

    print(f"Test metrics: {eval_results['metrics']}")

    # Log to MLflow
    evaluator.log_to_mlflow(eval_results, trainer.run_id)

    return eval_results


def run_model_registration(config, run_id):
    """Register model in MLflow."""
    print("\n" + "=" * 60)
    print("STEP 6: Model Registration")
    print("=" * 60)

    registry = ModelRegistry(config)
    version = registry.register_model(run_id)
    print(f"Model registered: version {version}")

    # Transition to Staging
    registry.transition_stage(
        registry.mlflow_config.registered_model_name,
        version,
        "Staging",
    )
    print("Model transitioned to Staging")

    return version


def run_drift_detection(config, X_train, y_train):
    """Run drift detection."""
    print("\n" + "=" * 60)
    print("STEP 7: Drift Detection")
    print("=" * 60)

    # Prepare reference data
    train_df = X_train.copy()
    train_df[config.data.target_column] = y_train

    detector = DriftDetector(config)
    detector.set_reference_data(train_df)
    detector.set_current_data(train_df)  # Using same data for demo

    drift_results = detector.detect_data_drift()
    print(detector.generate_drift_summary(drift_results))

    should_retrain, reason = detector.should_retrain(drift_results)
    print(f"Should retrain: {should_retrain} - {reason}")

    return drift_results


def run_performance_monitoring(config, version, run_id, eval_results, data_size):
    """Log performance metrics."""
    print("\n" + "=" * 60)
    print("STEP 8: Performance Monitoring")
    print("=" * 60)

    monitor = PerformanceMonitor(config)
    snapshot = monitor.log_performance(
        model_version=str(version),
        run_id=run_id,
        metrics=eval_results["metrics"],
        data_size=data_size,
    )

    print(f"Performance logged: {snapshot.timestamp}")

    # Check for performance drop
    should_retrain, reason = monitor.should_retrain()
    print(f"Performance drop detected: {should_retrain} - {reason}")

    print("\n" + monitor.generate_monitoring_report())

    return monitor


def main():
    parser = argparse.ArgumentParser(description="Run MLOps Retraining Pipeline")
    parser.add_argument("--dataset", default="credit-g", help="Dataset name")
    parser.add_argument("--run-name", help="MLflow run name")
    parser.add_argument("--skip-drift", action="store_true", help="Skip drift detection")
    parser.add_argument("--skip-monitoring", action="store_true", help="Skip performance monitoring")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file path")
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    print("=" * 60)
    print("MLOps Automated Retraining Pipeline")
    print("=" * 60)

    try:
        # Step 1: Data Ingestion
        X_train, X_test, y_train, y_test = run_data_ingestion(config, args.dataset)

        # Step 2: Data Validation
        run_data_validation(config, X_train, y_train)

        # Step 3: Feature Engineering
        fe, X_train_transformed, X_test_transformed = run_feature_engineering(
            config, X_train, y_train, X_test
        )

        # Step 4: Model Training
        trainer, train_results = run_model_training(
            config, X_train, y_train, X_test, y_test, args.run_name
        )

        # Step 5: Model Evaluation
        eval_results = run_model_evaluation(config, trainer, X_test, y_test)

        # Step 6: Model Registration
        version = run_model_registration(config, train_results["run_id"])

        # Step 7: Drift Detection (optional)
        if not args.skip_drift:
            run_drift_detection(config, X_train, y_train)

        # Step 8: Performance Monitoring (optional)
        if not args.skip_monitoring:
            run_performance_monitoring(
                config, version, train_results["run_id"],
                eval_results, len(X_train)
            )

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Model Version: {version}")
        print(f"Run ID: {train_results['run_id']}")
        print(f"Test F1: {eval_results['metrics'].get('test_f1_weighted', 'N/A'):.4f}")

    except Exception as e:
        print(f"\nPIPELINE FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()