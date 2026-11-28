"""
Configuration loader for the MLOps pipeline.
Loads settings from YAML config file and environment variables.
"""
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataConfig(BaseModel):
    raw_path: str = "data/raw"
    processed_path: str = "data/processed"
    external_path: str = "data/external"
    target_column: str = "target"
    task_type: str = "classification"
    test_size: float = 0.2
    random_state: int = 42
    drift_threshold: float = 0.1


class ModelConfig(BaseModel):
    name: str = "xgboost_classifier"
    version: str = "1.0.0"
    task_type: str = "classification"
    metrics: list[str] = Field(default_factory=lambda: ["accuracy", "f1", "roc_auc", "precision", "recall"])
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)


class MLflowConfig(BaseModel):
    tracking_uri: str = "sqlite:///mlflow.db"
    artifact_uri: str = "mlartifacts"
    experiment_name: str = "retraining_pipeline"
    model_name: str = "production_model"
    registered_model_name: str = "xgboost_classifier_prod"


class DVCConfig(BaseModel):
    remote_name: str = "myremote"
    remote_url: str = "s3://my-bucket/mlops-data"


class AirflowConfig(BaseModel):
    dag_id: str = "ml_retraining_pipeline"
    schedule_interval: str = "@daily"
    start_date: str = "2024-01-01"
    catchup: bool = False
    max_active_runs: int = 1
    default_args: Dict[str, Any] = Field(default_factory=dict)


class EvidentlyConfig(BaseModel):
    reference_dataset: str = "data/processed/train.parquet"
    current_dataset: str = "data/processed/new_data.parquet"
    report_path: str = "reports/drift_report.html"
    dashboard_path: str = "reports/drift_dashboard.html"
    drift_share_threshold: float = 0.5


class ServingConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    model_path: str = "models/latest_model.joblib"
    workers: int = 4
    timeout: int = 30


class MonitoringConfig(BaseModel):
    prometheus_port: int = 9090
    metrics_prefix: str = "mlops_"
    log_level: str = "INFO"
    history_path: str = "monitoring/performance_history.json"


class RetrainingTriggerConfig(BaseModel):
    type: str
    config: Dict[str, Any] = Field(default_factory=dict)


class RetrainingConfig(BaseModel):
    triggers: list[RetrainingTriggerConfig] = Field(default_factory=list)


class SlackConfig(BaseModel):
    enabled: bool = False
    webhook_url: str = ""


class EmailConfig(BaseModel):
    enabled: bool = False
    smtp_server: str = ""
    smtp_port: int = 587
    username: str = ""
    password: str = ""
    recipients: list[str] = Field(default_factory=list)


class NotificationsConfig(BaseModel):
    slack: SlackConfig = Field(default_factory=SlackConfig)
    email: EmailConfig = Field(default_factory=EmailConfig)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    project_name: str = "mlops-retraining-pipeline"
    project_version: str = "0.1.0"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    dvc: DVCConfig = Field(default_factory=DVCConfig)
    airflow: AirflowConfig = Field(default_factory=AirflowConfig)
    evidently: EvidentlyConfig = Field(default_factory=EvidentlyConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    retraining: RetrainingConfig = Field(default_factory=RetrainingConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)


_settings: Optional[Settings] = None


def load_config(config_path: Optional[str] = None) -> Settings:
    """Load configuration from YAML file and environment variables."""
    global _settings

    if _settings is not None:
        return _settings

    import os

    # Allow overriding the config file location via CONFIG_PATH env var
    config_path = config_path or os.environ.get("CONFIG_PATH") or "configs/config.yaml"

    config_data: Dict[str, Any] = {}

    if Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}

    _settings = Settings(**config_data)
    return _settings


def get_settings() -> Settings:
    """Get cached settings instance."""
    if _settings is None:
        return load_config("configs/config.yaml")
    return _settings


def reload_config(config_path: Optional[str] = None) -> Settings:
    """Force reload configuration."""
    global _settings
    _settings = None
    return load_config(config_path)