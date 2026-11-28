"""
Feature engineering module for transforming raw data into model-ready features.
"""
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

from src.config import get_settings


class FeatureEngineer:
    """
    Handles feature engineering pipeline:
    - Missing value imputation
    - Categorical encoding
    - Numerical scaling
    - Feature selection
    - Custom transformations
    """

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.model_config = self.config.model
        self.data_config = self.config.data
        self.processed_path = Path(self.data_config.processed_path)

        self.numeric_features: List[str] = []
        self.categorical_features: List[str] = []
        self.target_column = self.data_config.target_column

        self.preprocessor: Optional[ColumnTransformer] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.is_fitted = False

    def identify_feature_types(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """Automatically identify numeric and categorical features."""
        # Exclude target column
        feature_cols = [c for c in df.columns if c != self.target_column]

        numeric = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        categorical = df[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist()

        self.numeric_features = numeric
        self.categorical_features = categorical

        print(f"Identified {len(numeric)} numeric and {len(categorical)} categorical features")
        return numeric, categorical

    def build_preprocessor(self) -> ColumnTransformer:
        """Build the preprocessing pipeline."""
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer, self.categorical_features),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

        self.preprocessor = preprocessor
        return preprocessor

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureEngineer":
        """Fit the feature engineering pipeline."""
        self.identify_feature_types(X)
        self.build_preprocessor()
        self.preprocessor.fit(X)

        # Fit label encoder for target if classification
        if self.model_config.task_type == "classification" and y is not None:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(y)

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted pipeline."""
        if not self.is_fitted:
            raise ValueError("FeatureEngineer not fitted. Call fit() first.")
        return self.preprocessor.transform(X)

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)

    def get_feature_names(self) -> List[str]:
        """Get feature names after transformation."""
        if not self.is_fitted:
            raise ValueError("FeatureEngineer not fitted. Call fit() first.")
        return self.preprocessor.get_feature_names_out().tolist()

    def save(self, path: Optional[str] = None) -> None:
        """Save fitted feature engineer to disk."""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted FeatureEngineer")

        save_path = path or str(self.processed_path / "feature_engineer.joblib")
        joblib.dump(
            {
                "preprocessor": self.preprocessor,
                "label_encoder": self.label_encoder,
                "numeric_features": self.numeric_features,
                "categorical_features": self.categorical_features,
                "target_column": self.target_column,
                "is_fitted": self.is_fitted,
            },
            save_path,
        )
        print(f"Feature engineer saved to: {save_path}")

    @classmethod
    def load(cls, path: str) -> "FeatureEngineer":
        """Load fitted feature engineer from disk."""
        data = joblib.load(path)
        engineer = cls()
        engineer.preprocessor = data["preprocessor"]
        engineer.label_encoder = data["label_encoder"]
        engineer.numeric_features = data["numeric_features"]
        engineer.categorical_features = data["categorical_features"]
        engineer.target_column = data["target_column"]
        engineer.is_fitted = data["is_fitted"]
        return engineer

    def transform_target(self, y: pd.Series) -> np.ndarray:
        """Transform target variable."""
        if self.label_encoder is not None:
            return self.label_encoder.transform(y)
        return y.values

    def inverse_transform_target(self, y: np.ndarray) -> np.ndarray:
        """Inverse transform target variable."""
        if self.label_encoder is not None:
            return self.label_encoder.inverse_transform(y)
        return y


class CustomFeatureTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer for domain-specific feature engineering."""

    def __init__(self, features_to_create: Optional[List[str]] = None):
        self.features_to_create = features_to_create or []

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "CustomFeatureTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_new = X.copy()

        # Example custom features - customize for your domain
        if "ratio" in self.features_to_create:
            numeric_cols = X_new.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 2:
                X_new["feature_ratio"] = X_new[numeric_cols[0]] / (X_new[numeric_cols[1]] + 1e-8)

        if "interaction" in self.features_to_create:
            numeric_cols = X_new.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) >= 2:
                X_new["feature_interaction"] = X_new[numeric_cols[0]] * X_new[numeric_cols[1]]

        if "polynomial" in self.features_to_create:
            numeric_cols = X_new.select_dtypes(include=[np.number]).columns
            for col in numeric_cols[:3]:  # Limit to first 3 to avoid explosion
                X_new[f"{col}_squared"] = X_new[col] ** 2

        return X_new