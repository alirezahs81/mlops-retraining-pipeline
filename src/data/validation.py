"""
Data validation module for checking data quality and schema.
"""
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from enum import Enum

from src.config import get_settings


class ValidationSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class ValidationResult:
    check_name: str
    severity: ValidationSeverity
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    passed: bool = True


class DataValidator:
    """Validates data quality and schema compliance."""

    def __init__(self, config=None):
        self.config = config or get_settings().data
        self.results: List[ValidationResult] = []

    def _add_result(
        self,
        check_name: str,
        severity: ValidationSeverity,
        message: str,
        passed: bool,
        details: Optional[Dict[str, Any]] = None,
    ) -> ValidationResult:
        result = ValidationResult(
            check_name=check_name,
            severity=severity,
            message=message,
            passed=passed,
            details=details or {},
        )
        self.results.append(result)
        return result

    def check_schema(self, df: pd.DataFrame, expected_columns: Optional[List[str]] = None) -> ValidationResult:
        """Check if dataframe has expected columns."""
        missing = []
        extra = []

        if expected_columns:
            missing = [c for c in expected_columns if c not in df.columns]
            extra = [c for c in df.columns if c not in expected_columns]

        passed = len(missing) == 0
        severity = ValidationSeverity.ERROR if not passed else ValidationSeverity.INFO
        message = f"Schema check: {'PASSED' if passed else 'FAILED'}"
        if missing:
            message += f" - Missing columns: {missing}"
        if extra:
            message += f" - Extra columns: {extra}"

        return self._add_result("schema_check", severity, message, passed, {"missing": missing, "extra": extra})

    def check_missing_values(self, df: pd.DataFrame, threshold: float = 0.5) -> ValidationResult:
        """Check for missing values above threshold."""
        missing_pct = df.isnull().mean()
        high_missing = missing_pct[missing_pct > threshold].index.tolist()

        passed = len(high_missing) == 0
        severity = ValidationSeverity.WARNING if not passed else ValidationSeverity.INFO
        message = f"Missing values check: {'PASSED' if passed else 'FAILED'}"
        if high_missing:
            message += f" - Columns with >{threshold*100}% missing: {high_missing}"

        return self._add_result(
            "missing_values_check",
            severity,
            message,
            passed,
            {"missing_percentages": missing_pct.to_dict(), "high_missing_columns": high_missing},
        )

    def check_duplicates(self, df: pd.DataFrame, subset: Optional[List[str]] = None) -> ValidationResult:
        """Check for duplicate rows."""
        dup_count = df.duplicated(subset=subset).sum()
        dup_pct = dup_count / len(df) * 100

        passed = dup_count == 0
        severity = ValidationSeverity.WARNING if not passed else ValidationSeverity.INFO
        message = f"Duplicates check: {'PASSED' if passed else 'FAILED'} - Found {dup_count} duplicates ({dup_pct:.2f}%)"

        return self._add_result(
            "duplicates_check", severity, message, passed, {"duplicate_count": int(dup_count), "duplicate_percentage": dup_pct}
        )

    def check_target_distribution(
        self, df: pd.DataFrame, target_column: Optional[str] = None, min_class_samples: int = 10
    ) -> ValidationResult:
        """Check target variable distribution for classification."""
        target_col = target_column or self.config.target_column

        if target_col not in df.columns:
            return self._add_result(
                "target_distribution_check",
                ValidationSeverity.ERROR,
                f"Target column '{target_col}' not found",
                False,
            )

        value_counts = df[target_col].value_counts()
        min_samples = value_counts.min()
        class_balance = min_samples / value_counts.max()

        passed = min_samples >= min_class_samples
        severity = ValidationSeverity.WARNING if not passed else ValidationSeverity.INFO
        message = f"Target distribution: {'PASSED' if passed else 'FAILED'} - Min class samples: {min_samples}, Balance ratio: {class_balance:.3f}"

        return self._add_result(
            "target_distribution_check",
            severity,
            message,
            passed,
            {"class_distribution": value_counts.to_dict(), "min_class_samples": int(min_samples), "balance_ratio": class_balance},
        )

    def check_data_types(self, df: pd.DataFrame, expected_types: Optional[Dict[str, str]] = None) -> ValidationResult:
        """Check data types match expectations."""
        mismatches = []

        if expected_types:
            for col, expected_type in expected_types.items():
                if col in df.columns:
                    actual_type = str(df[col].dtype)
                    if expected_type not in actual_type and not (expected_type == "numeric" and np.issubdtype(df[col].dtype, np.number)):
                        mismatches.append({"column": col, "expected": expected_type, "actual": actual_type})

        passed = len(mismatches) == 0
        severity = ValidationSeverity.WARNING if not passed else ValidationSeverity.INFO
        message = f"Data types check: {'PASSED' if passed else 'FAILED'}"
        if mismatches:
            message += f" - Mismatches: {mismatches}"

        return self._add_result(
            "data_types_check", severity, message, passed, {"mismatches": mismatches, "actual_types": {c: str(df[c].dtype) for c in df.columns}}
        )

    def check_outliers(self, df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5) -> ValidationResult:
        """Check for outliers in numeric columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_info = {}

        for col in numeric_cols:
            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - threshold * IQR
                upper = Q3 + threshold * IQR
                outliers = df[(df[col] < lower) | (df[col] > upper)]
            elif method == "zscore":
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = df[z_scores > threshold]
            else:
                continue

            outlier_info[col] = {"count": len(outliers), "percentage": len(outliers) / len(df) * 100}

        total_outliers = sum(v["count"] for v in outlier_info.values())
        # Outliers are informational, not a validation failure
        passed = True
        severity = ValidationSeverity.INFO
        message = f"Outliers check: {'PASSED' if passed else 'FOUND'} - Total outliers: {total_outliers}"

        return self._add_result(
            "outliers_check", severity, message, passed, {"outlier_details": outlier_info, "total_outliers": total_outliers}
        )

    def validate(self, df: pd.DataFrame, expected_columns: Optional[List[str]] = None, expected_types: Optional[Dict[str, str]] = None) -> List[ValidationResult]:
        """Run all validation checks."""
        self.results = []

        self.check_schema(df, expected_columns)
        self.check_missing_values(df)
        self.check_duplicates(df)
        self.check_target_distribution(df)
        self.check_data_types(df, expected_types)
        self.check_outliers(df)

        return self.results

    def get_summary(self) -> Dict[str, Any]:
        """Get validation summary."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed
        errors = sum(1 for r in self.results if r.severity == ValidationSeverity.ERROR and not r.passed)
        warnings = sum(1 for r in self.results if r.severity == ValidationSeverity.WARNING and not r.passed)

        return {
            "total_checks": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "warnings": warnings,
            "overall_status": "PASSED" if errors == 0 else "FAILED",
            "results": [
                {
                    "check": r.check_name,
                    "severity": r.severity.value,
                    "message": r.message,
                    "passed": r.passed,
                    "details": r.details,
                }
                for r in self.results
            ],
        }

    def print_report(self) -> None:
        """Print validation report."""
        summary = self.get_summary()
        print("\n" + "=" * 60)
        print("DATA VALIDATION REPORT")
        print("=" * 60)
        print(f"Overall Status: {summary['overall_status']}")
        print(f"Checks: {summary['passed']}/{summary['total_checks']} passed")
        print(f"Errors: {summary['errors']}, Warnings: {summary['warnings']}")
        print("-" * 60)

        for result in summary["results"]:
            status = "✓" if result["passed"] else "✗"
            print(f"{status} [{result['severity'].upper()}] {result['check']}: {result['message']}")

        print("=" * 60 + "\n")