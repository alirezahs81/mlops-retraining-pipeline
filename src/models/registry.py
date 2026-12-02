"""
MLflow Model Registry helpers: register, transition stages, load models.
"""
from typing import Any, Dict, List, Optional
import mlflow
from mlflow.tracking import MlflowClient
from mlflow.exceptions import RestException

from src.config import get_settings


class ModelRegistry:
    """
    Thin wrapper around MLflow Model Registry.

    Supports:
    - Registering a model from a run
    - Stage transitions (None → Staging → Production → Archived)
    - Loading production / staging models
    """

    def __init__(self, config=None):
        self.config = config or get_settings()
        self.mlflow_config = self.config.mlflow

        mlflow.set_tracking_uri(self.mlflow_config.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.mlflow_config.tracking_uri)

    def register_model(
        self,
        run_id: str,
        model_name: Optional[str] = None,
        artifact_path: str = "model",
    ) -> str:
        """
        Register the model artifact from a given run.

        Returns:
            The new model version as a string.
        """
        name = model_name or self.mlflow_config.registered_model_name
        model_uri = f"runs:/{run_id}/{artifact_path}"

        # Ensure the registered model exists
        try:
            self.client.get_registered_model(name)
        except RestException:
            self.client.create_registered_model(name)

        mv = mlflow.register_model(model_uri, name)
        print(f"Registered model '{name}' version {mv.version} from run {run_id}")
        return str(mv.version)

    def transition_stage(
        self,
        model_name: str,
        version: str,
        stage: str,
        archive_existing: bool = True,
    ) -> None:
        """
        Transition a model version to a new stage.

        Stages: None, Staging, Production, Archived
        """
        stage = stage.capitalize()
        if stage not in {"None", "Staging", "Production", "Archived"}:
            raise ValueError(f"Invalid stage: {stage}")

        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage,
            archive_existing_versions=archive_existing,
        )
        print(f"Transitioned {model_name} v{version} → {stage}")

    def promote_to_production(
        self,
        model_name: Optional[str] = None,
        version: Optional[str] = None,
    ) -> str:
        """
        Promote a model version to Production.

        If version is not provided, promotes the latest Staging version.
        Returns the promoted version.
        """
        name = model_name or self.mlflow_config.registered_model_name

        if version is None:
            versions = self.client.get_latest_versions(name, stages=["Staging"])
            if not versions:
                # Fallback: latest version overall
                versions = self.client.get_latest_versions(name)
            if not versions:
                raise ValueError(f"No versions found for model '{name}'")
            version = str(versions[0].version)

        self.transition_stage(name, version, "Production", archive_existing=True)
        return str(version)

    def get_latest_version(
        self, model_name: str, stage: Optional[str] = None
    ) -> Optional[int]:
        """Return the latest version number for a model (optionally filtered by stage)."""
        stages = [stage] if stage else None
        try:
            versions = self.client.get_latest_versions(model_name, stages=stages)
            if versions:
                return int(versions[0].version)
        except Exception as e:
            print(f"Could not get latest version for {model_name}: {e}")
        return None

    def load_production_model(self, model_name: Optional[str] = None):
        """
        Load the current Production model.

        Falls back to Staging if no Production version exists.
        """
        name = model_name or self.mlflow_config.registered_model_name

        # Prefer Production
        versions = self.client.get_latest_versions(name, stages=["Production"])
        if not versions:
            versions = self.client.get_latest_versions(name, stages=["Staging"])
        if not versions:
            versions = self.client.get_latest_versions(name)

        if not versions:
            raise ValueError(f"No registered versions found for model '{name}'")

        version = versions[0].version
        model_uri = f"models:/{name}/{version}"

        try:
            model = mlflow.xgboost.load_model(model_uri)
        except Exception:
            model = mlflow.sklearn.load_model(model_uri)

        print(f"Loaded model '{name}' version {version}")
        return model

    def list_versions(self, model_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """List all versions of a registered model."""
        name = model_name or self.mlflow_config.registered_model_name
        versions = self.client.search_model_versions(f"name='{name}'")
        return [
            {
                "version": v.version,
                "stage": v.current_stage,
                "run_id": v.run_id,
                "status": v.status,
                "creation_timestamp": v.creation_timestamp,
            }
            for v in versions
        ]
