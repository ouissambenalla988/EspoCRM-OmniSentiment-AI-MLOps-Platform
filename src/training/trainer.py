"""
Generic training loop for ATE and ASC models, with MLflow integration.
"""

import logging
import time
from typing import Dict, Optional

import mlflow
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Dict,
    device: torch.device,
    task_name: str = "ate",
    mlflow_run: Optional[mlflow.ActiveRun] = None,
) -> Dict[str, float]:
    """Train a model (ATE or ASC) with MLflow logging.

    Args:
        model: ATEModel or ASCModel
        train_loader: training DataLoader
        val_loader: validation DataLoader
        config: training config dict (epochs, lr, etc.)
        device: torch device
        task_name: "ate" or "asc"
        mlflow_run: active MLflow run (optional)

    Returns:
        Dict with best metrics.
    """
    model.to(device)

    # Optimizer & scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    total_steps = len(train_loader) * config["epochs"]
    warmup_steps = int(total_steps * config.get("warmup_ratio", 0.1))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    best_metrics: Dict[str, float] = {}
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}

    for epoch in range(config["epochs"]):
        # ── Training ──────────────────────────────────────
        model.train()
        total_train_loss = 0.0
        train_steps = 0
        pbar = tqdm(train_loader, desc=f"[{task_name.upper()}] Epoch {epoch + 1}/{config['epochs']}")

        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.get("max_grad_norm", 1.0)
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_train_loss += loss.item()
            train_steps += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train_loss = total_train_loss / max(train_steps, 1)

        # ── Validation ────────────────────────────────────
        model.eval()
        total_val_loss = 0.0
        val_steps = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                total_val_loss += outputs["loss"].item()
                val_steps += 1

                logits = outputs["logits"]
                if logits.dim() == 3:
                    # Token classification (ATE)
                    preds = torch.argmax(logits, dim=-1)
                    mask = batch["labels"] != -100
                    all_preds.extend(preds[mask].cpu().tolist())
                    all_labels.extend(batch["labels"][mask].cpu().tolist())
                else:
                    # Sequence classification (ASC)
                    preds = torch.argmax(logits, dim=-1)
                    all_preds.extend(preds.cpu().tolist())
                    all_labels.extend(batch["labels"].cpu().tolist())

        avg_val_loss = total_val_loss / max(val_steps, 1)

        # Simple accuracy
        correct = sum(p == l for p, l in zip(all_preds, all_labels))
        accuracy = correct / max(len(all_preds), 1)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        logger.info(
            "[%s] Epoch %d/%d — train_loss: %.4f | val_loss: %.4f | accuracy: %.4f",
            task_name.upper(),
            epoch + 1,
            config["epochs"],
            avg_train_loss,
            avg_val_loss,
            accuracy,
        )

        # MLflow logging
        if mlflow_run:
            mlflow.log_metrics(
                {
                    f"{task_name}_train_loss": avg_train_loss,
                    f"{task_name}_val_loss": avg_val_loss,
                    f"{task_name}_accuracy": accuracy,
                },
                step=epoch,
            )

        # Track best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_metrics = {
                "best_epoch": epoch + 1,
                "best_val_loss": avg_val_loss,
                "best_accuracy": accuracy,
            }

    return best_metrics
