"""
Data ingestion module for loading and preprocessing raw data.
"""
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import get_settings


class DataIngestion:
    """Handles data loading from various sources."""

    def __init__(self, config=None):
        self.config = config or get_settings().data
        self.raw_path = Path(self.config.raw_path)
        self.processed_path = Path(self.config.processed_path)
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.processed_path.mkdir(parents=True, exist_ok=True)

    def fetch_sample_data(self, dataset_name: str = "credit-g") -> pd.DataFrame:
        """
        Fetch sample dataset from OpenML for demonstration.
        In production, replace with your data source (DB, S3, API, etc.)
        """
        print(f"Fetching dataset: {dataset_name}")
        data = fetch_openml(name=dataset_name, version=1, as_frame=True, parser="pandas")
        df = data.frame

        # Save raw data
        raw_file = self.raw_path / f"{dataset_name}_raw.parquet"
        df.to_parquet(raw_file, index=False)
        print(f"Raw data saved to: {raw_file}")

        return df

    def load_raw_data(self, file_path: str) -> pd.DataFrame:
        """Load raw data from file."""
        path = Path(file_path)
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        elif path.suffix == ".csv":
            return pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def split_data(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        test_size: Optional[float] = None,
        random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into train/test sets."""
        target_col = target_column if target_column is not None else self.config.target_column
        test_sz = test_size if test_size is not None else self.config.test_size
        rs = random_state if random_state is not None else self.config.random_state

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")

        X = df.drop(columns=[target_col])
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_sz, random_state=rs, stratify=y if self.config.task_type == "classification" else None
        )

        return X_train, X_test, y_train, y_test

    def save_processed_data(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        prefix: str = "train",
    ) -> None:
        """Save processed train/test data."""
        # Save as parquet for efficiency.
        # The split data keeps its original (shuffled) index, so it is preserved
        # to make save -> load a faithful round-trip.
        X_train.to_parquet(self.processed_path / f"{prefix}_X.parquet")
        X_test.to_parquet(self.processed_path / "test_X.parquet")
        y_train.to_frame(name=self.config.target_column).to_parquet(
            self.processed_path / f"{prefix}_y.parquet"
        )
        y_test.to_frame(name=self.config.target_column).to_parquet(
            self.processed_path / "test_y.parquet"
        )

        # Also save combined for drift detection
        train_df = X_train.copy()
        train_df[self.config.target_column] = y_train
        train_df.to_parquet(self.processed_path / f"{prefix}.parquet")


        test_df = X_test.copy()
        test_df[self.config.target_column] = y_test
        test_df.to_parquet(self.processed_path / "test.parquet", index=False)

        print(f"Processed data saved to: {self.processed_path}")

    def load_processed_data(self, prefix: str = "train") -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Load processed train/test data."""
        X_train = pd.read_parquet(self.processed_path / f"{prefix}_X.parquet")
        X_test = pd.read_parquet(self.processed_path / "test_X.parquet")
        y_train = pd.read_parquet(self.processed_path / f"{prefix}_y.parquet").squeeze()
        y_test = pd.read_parquet(self.processed_path / "test_y.parquet").squeeze()
        return X_train, X_test, y_train, y_test

    def run_ingestion_pipeline(self, dataset_name: str = "credit-g") -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Run complete ingestion pipeline."""
        df = self.fetch_sample_data(dataset_name)
        X_train, X_test, y_train, y_test = self.split_data(df)
        self.save_processed_data(X_train, X_test, y_train, y_test)
        return X_train, X_test, y_train, y_test