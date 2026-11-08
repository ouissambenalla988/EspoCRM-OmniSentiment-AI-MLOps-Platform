"""
MLflow utilities for experiment tracking, model logging, and registry management.

Workflow:
    1. setup_mlflow()           → configure tracking URI & experiment
    2. Train models, log metrics
    3. log_model_to_registry()  → register the model with a version
    4. promote_model()          → transition version to Staging/Production
"""

import logging
from typing import Any, Dict, Optional

import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def setup_mlflow(
    tracking_uri: str = "mlruns",
    experiment_name: str = "ABSA-DistilBERT",
) -> MlflowClient:
    """Initialise MLflow tracking.

    Args:
        tracking_uri: Local or remote tracking URI.
        experiment_name: Name of the experiment to log to.

    Returns:
        MlflowClient instance.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()
    logger.info(
        "MLflow configured — tracking_uri=%s  experiment=%s",
        tracking_uri,
        experiment_name,
    )
    return client


def log_model_to_registry(
    model: Any,
    artifact_path: str,
    registered_model_name: str,
    params: Optional[Dict] = None,
    metrics: Optional[Dict] = None,
    tags: Optional[Dict] = None,
    input_example: Optional[Any] = None,
) -> str:
    """Log a PyTorch model to MLflow and register it.

    Must be called inside an active mlflow.start_run() context.

    Returns:
        The model version string.
    """
    # Log parameters
    if params:
        mlflow.log_params(params)

    # Log metrics
    if metrics:
        mlflow.log_metrics(metrics)

    # Log tags
    if tags:
        for k, v in tags.items():
            mlflow.set_tag(k, v)

    # Log and register model
    model_info = mlflow.pytorch.log_model(
        pytorch_model=model,
        artifact_path=artifact_path,
        registered_model_name=registered_model_name,
        input_example=input_example,
    )

    logger.info(
        "Model registered: %s (uri=%s)",
        registered_model_name,
        model_info.model_uri,
    )

    # Get latest version number
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{registered_model_name}'")
    if versions:
        latest = max(versions, key=lambda v: int(v.version))
        logger.info("  → version %s", latest.version)
        return latest.version

    return "1"


def promote_model(
    model_name: str,
    version: str,
    stage: str = "Staging",
) -> None:
    """Transition a registered model version to a new stage.

    Stages: None → Staging → Production → Archived
    """
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
    )
    logger.info("Model %s v%s → %s", model_name, version, stage)


def load_model_from_registry(
    model_name: str,
    stage: str = "Production",
) -> Any:
    """Load a model from the MLflow registry by name and stage.

    Args:
        model_name: Registered model name.
        stage: Model stage (Staging, Production, etc.)

    Returns:
        The loaded PyTorch model.
    """
    model_uri = f"models:/{model_name}/{stage}"
    logger.info("Loading model from %s", model_uri)
    return mlflow.pytorch.load_model(model_uri)
