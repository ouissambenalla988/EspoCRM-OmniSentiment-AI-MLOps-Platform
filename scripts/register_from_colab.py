"""
Fallback: Register models in local MLflow from downloaded Colab artifacts.

Usage (Docker):
    1. Run the Colab notebook (it saves a .zip with models + metrics)
    2. Download the zip and extract to data/colab_export/
    3. Run:  docker compose run --rm task python scripts/register_from_colab.py

This script reads the exported models and registers them in local MLflow.
Uses MLFLOW_TRACKING_URI env var (set by docker-compose) or falls back to http://localhost:5000.
"""

import json
import os
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPORT_DIR = PROJECT_ROOT / "data" / "colab_export"


def main():
    print("=" * 55)
    print("  Register Colab models in local MLflow")
    print("=" * 55)

    if not EXPORT_DIR.exists():
        print(f"\n❌ Export directory not found: {EXPORT_DIR}")
        print("   Download the zip from Colab and extract it there.")
        sys.exit(1)

    # Load metrics
    metrics_file = EXPORT_DIR / "metrics.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            metrics = json.load(f)
        print(f"\n📊 Loaded metrics from Colab:")
        for k, v in metrics.items():
            print(f"   {k}: {v}")
    else:
        metrics = {}
        print("\n⚠️  No metrics.json found, continuing without metrics")

    # Setup MLflow (uses env var MLFLOW_TRACKING_URI from docker-compose, or fallback)
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ABSA-DistilBERT")
    print(f"   MLflow URI: {tracking_uri}")
    client = MlflowClient()

    # Register ATE model
    ate_path = EXPORT_DIR / "ate_model.pt"
    if ate_path.exists():
        print(f"\n📦 Registering ATE model...")
        # Need to reconstruct the model architecture first
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.models.ate_model import ATEModel

        ate_model = ATEModel(model_name="distilbert-base-uncased", num_labels=3)
        ate_model.load_state_dict(torch.load(str(ate_path), map_location="cpu"))

        with mlflow.start_run(run_name="ATE-from-Colab") as run:
            ate_metrics = {k: v for k, v in metrics.items() if "ate" in k}
            if ate_metrics:
                mlflow.log_metrics(ate_metrics)
            mlflow.log_params({
                "task": "ATE",
                "backbone": "distilbert-base-uncased",
                "source": "Google Colab GPU",
            })
            mlflow.set_tag("origin", "colab-export")

            mlflow.pytorch.log_model(
                pytorch_model=ate_model,
                artifact_path="ate_model",
                registered_model_name="absa-ate-distilbert",
            )
            print(f"   ✅ ATE registered (run: {run.info.run_id})")

        # Promote
        versions = client.search_model_versions("name='absa-ate-distilbert'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            client.transition_model_version_stage(
                name="absa-ate-distilbert", version=latest.version, stage="Production"
            )
            print(f"   🏭 ATE v{latest.version} → Production")
    else:
        print(f"\n⚠️  ATE model not found: {ate_path}")

    # Register ASC model
    asc_path = EXPORT_DIR / "asc_model.pt"
    if asc_path.exists():
        print(f"\n📦 Registering ASC model...")
        from src.models.asc_model import ASCModel

        asc_model = ASCModel(model_name="distilbert-base-uncased", num_labels=3)
        asc_model.load_state_dict(torch.load(str(asc_path), map_location="cpu"))

        with mlflow.start_run(run_name="ASC-from-Colab") as run:
            asc_metrics = {k: v for k, v in metrics.items() if "asc" in k}
            if asc_metrics:
                mlflow.log_metrics(asc_metrics)
            mlflow.log_params({
                "task": "ASC",
                "backbone": "distilbert-base-uncased",
                "source": "Google Colab GPU",
            })
            mlflow.set_tag("origin", "colab-export")

            mlflow.pytorch.log_model(
                pytorch_model=asc_model,
                artifact_path="asc_model",
                registered_model_name="absa-asc-distilbert",
            )
            print(f"   ✅ ASC registered (run: {run.info.run_id})")

        # Promote
        versions = client.search_model_versions("name='absa-asc-distilbert'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            client.transition_model_version_stage(
                name="absa-asc-distilbert", version=latest.version, stage="Production"
            )
            print(f"   🏭 ASC v{latest.version} → Production")
    else:
        print(f"\n⚠️  ASC model not found: {asc_path}")

    print(f"\n{'='*55}")
    print("✅ Done! View models at: http://localhost:5000")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
