"""
Data ingestion and validation module.
"""
from .ingestion import DataIngestion
from .validation import DataValidator

__all__ = ["DataIngestion", "DataValidator"]