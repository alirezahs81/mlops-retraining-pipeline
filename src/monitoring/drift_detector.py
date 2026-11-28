"""
Data and concept drift detection using Evidently AI.
"""
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
import json

from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset, TargetDriftPreset, DataQualityPreset
from evidently.legacy.metrics import (
    DatasetDriftMetric,
    DatasetMissingValuesMetric,
    ColumnDriftMetric,
    ColumnSummaryMetric,
)
from evidently.legacy.test_suite import TestSuite
from evidently.legacy.tests import (
    TestNumberOfDriftedColumns,
    TestShareOfDriftedColumns,
    TestColumnDrift,
    TestNumberOfMissingValues,
    TestNumberOfDuplicatedRows,
)

from src.config import get_settings


class DriftDetector:
    """Detects data drift, target drift, and data quality issues."""

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.evidently_config = self.config.evidently
        self.data_config = self.config.data

        self.reference_data: Optional[pd.DataFrame] = None
        self.current_data: Optional[pd.DataFrame] = None

        self.report_path = Path(self.evidently_config.report_path)
        self.dashboard_path = Path(self.evidently_config.dashboard_path)
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.dashboard_path.parent.mkdir(parents=True, exist_ok=True)

    def set_reference_data(self, data: pd.DataFrame) -> None:
        """Set reference (training) data."""
        self.reference_data = data.copy()
        print(f"Reference data set: {len(self.reference_data)} rows, {len(self.reference_data.columns)} columns")

    def set_current_data(self, data: pd.DataFrame) -> None:
        """Set current (new) data for comparison."""
        self.current_data = data.copy()
        print(f"Current data set: {len(self.current_data)} rows, {len(self.current_data.columns)} columns")

    def load_reference_data(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load reference data from file."""
        path = path or self.evidently_config.reference_dataset
        self.reference_data = pd.read_parquet(path)
        return self.reference_data

    def load_current_data(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load current data from file."""
        path = path or self.evidently_config.current_dataset
        self.current_data = pd.read_parquet(path)
        return self.current_data

    def detect_data_drift(
        self,
        reference_data: Optional[pd.DataFrame] = None,
        current_data: Optional[pd.DataFrame] = None,
        column_mapping: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Detect data drift between reference and current datasets.

        Returns:
            Dictionary with drift metrics and test results
        """
        ref_data = reference_data or self.reference_data
        curr_data = current_data or self.current_data

        if ref_data is None or curr_data is None:
            raise ValueError("Reference and current data must be set")

        # Align columns
        common_cols = list(set(ref_data.columns) & set(curr_data.columns))
        ref_data = ref_data[common_cols]
        curr_data = curr_data[common_cols]

        # Create drift report
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_data, current_data=curr_data, column_mapping=column_mapping)

        # Run tests
        test_suite = TestSuite(tests=[
            TestNumberOfDriftedColumns(),
            # evidently >=0.6 uses comparison kwargs (lt) instead of `threshold`:
            # the suite passes while the drifted share stays below the threshold.
            TestShareOfDriftedColumns(lt=self.evidently_config.drift_share_threshold),
        ])
        test_suite.run(reference_data=ref_data, current_data=curr_data, column_mapping=column_mapping)

        # Save reports
        report.save_html(str(self.report_path))
        test_suite.save_html(str(self.dashboard_path))

        # Extract results
        results = self._extract_drift_results(report, test_suite)

        print(f"Drift detection completed. Report: {self.report_path}")
        print(f"Drifted features: {results['n_drifted_features']}/{results['n_features']}")
        print(f"Drift share: {results['drift_share']:.3f}")

        return results

    def detect_target_drift(
        self,
        reference_data: Optional[pd.DataFrame] = None,
        current_data: Optional[pd.DataFrame] = None,
        column_mapping: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Detect target/concept drift."""
        ref_data = reference_data or self.reference_data
        curr_data = current_data or self.current_data

        if ref_data is None or curr_data is None:
            raise ValueError("Reference and current data must be set")

        report = Report(metrics=[TargetDriftPreset()])
        report.run(reference_data=ref_data, current_data=curr_data, column_mapping=column_mapping)

        target_report_path = self.report_path.parent / "target_drift_report.html"
        report.save_html(str(target_report_path))

        # Extract target drift results
        result_dict = report.as_dict()
        metrics = result_dict.get("metrics", [])

        target_drift_info = {}
        for metric in metrics:
            if "target" in metric.get("metric", "").lower():
                target_drift_info = metric.get("result", {})
                break

        return {
            "target_drift_detected": target_drift_info.get("drift_detected", False),
            "target_drift_score": target_drift_info.get("drift_score", 0.0),
            "report_path": str(target_report_path),
        }

    def detect_data_quality(
        self,
        data: pd.DataFrame,
        reference_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Check data quality issues."""
        report = Report(metrics=[DataQualityPreset()])
        ref_data = reference_data or self.reference_data

        if ref_data is not None:
            report.run(reference_data=ref_data, current_data=data)
        else:
            report.run(current_data=data)

        quality_report_path = self.report_path.parent / "data_quality_report.html"
        report.save_html(str(quality_report_path))

        result_dict = report.as_dict()
        metrics = result_dict.get("metrics", [])

        quality_info = {}
        for metric in metrics:
            quality_info[metric.get("metric", "")] = metric.get("result", {})

        return {
            "quality_report": quality_info,
            "report_path": str(quality_report_path),
        }

    def _extract_drift_results(self, report: Report, test_suite: TestSuite) -> Dict[str, Any]:
        """Extract structured results from report and tests."""
        report_dict = report.as_dict()
        test_dict = test_suite.as_dict()

        # Get drift metrics
        metrics = report_dict.get("metrics", [])
        drift_metric = next((m for m in metrics if "datasetdrift" in m.get("metric", "").lower()), {})
        drift_result = drift_metric.get("result", {})

        n_features = drift_result.get("number_of_columns", 0)
        n_drifted = drift_result.get("number_of_drifted_columns", 0)
        drift_share = drift_result.get("share_of_drifted_columns", 0.0)

        # Get per-column drift
        column_drifts = {}
        for metric in metrics:
            if "columndrift" in metric.get("metric", "").lower():
                result = metric.get("result", {})
                col_name = result.get("column_name", "")
                column_drifts[col_name] = {
                    "drift_detected": result.get("drift_detected", False),
                    "drift_score": result.get("drift_score", 0.0),
                    "stattest": result.get("stattest_name", ""),
                }

        # Get test results
        test_results = {}
        for test in test_dict.get("tests", []):
            test_results[test.get("name", "")] = {
                "status": test.get("status", ""),
                "description": test.get("description", ""),
            }

        return {
            "n_features": n_features,
            "n_drifted_features": n_drifted,
            "drift_share": drift_share,
            "drift_detected": drift_share > self.evidently_config.drift_share_threshold,
            "column_drifts": column_drifts,
            "test_results": test_results,
            "report_path": str(self.report_path),
            "dashboard_path": str(self.dashboard_path),
        }

    def should_retrain(self, drift_results: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Determine if retraining should be triggered based on drift results.

        Returns:
            Tuple of (should_retrain, reason)
        """
        reasons = []

        # Check data drift
        if drift_results.get("drift_detected", False):
            reasons.append(f"Data drift detected: {drift_results['drift_share']:.1%} features drifted")

        # Check specific column drift
        column_drifts = drift_results.get("column_drifts", {})
        high_drift_cols = [
            col for col, info in column_drifts.items()
            if info.get("drift_score", 0) > 0.5
        ]
        if high_drift_cols:
            reasons.append(f"High drift in columns: {', '.join(high_drift_cols[:5])}")

        # Check test failures
        test_results = drift_results.get("test_results", {})
        for test_name, result in test_results.items():
            if result.get("status") == "FAIL":
                reasons.append(f"Test failed: {test_name}")

        should_retrain = len(reasons) > 0
        reason = "; ".join(reasons) if reasons else "No drift detected"

        return should_retrain, reason

    def generate_drift_summary(self, drift_results: Dict[str, Any]) -> str:
        """Generate human-readable drift summary."""
        lines = [
            "=" * 60,
            "DRIFT DETECTION SUMMARY",
            "=" * 60,
            f"Total Features: {drift_results['n_features']}",
            f"Drifted Features: {drift_results['n_drifted_features']}",
            f"Drift Share: {drift_results['drift_share']:.2%}",
            f"Drift Detected: {'YES' if drift_results['drift_detected'] else 'NO'}",
            "-" * 60,
        ]

        # Top drifted columns
        column_drifts = drift_results.get("column_drifts", {})
        if column_drifts:
            sorted_cols = sorted(
                column_drifts.items(),
                key=lambda x: x[1].get("drift_score", 0),
                reverse=True,
            )
            lines.append("Top Drifted Columns:")
            for col, info in sorted_cols[:10]:
                status = "🔴" if info.get("drift_detected") else "🟢"
                lines.append(f"  {status} {col}: score={info.get('drift_score', 0):.3f}, test={info.get('stattest', 'N/A')}")

        lines.append("=" * 60)
        return "\n".join(lines)