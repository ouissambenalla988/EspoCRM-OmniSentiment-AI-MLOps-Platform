"""
Evaluation utilities for ABSA models.

- ATE: Precision / Recall / F1 on aspect span extraction (seqeval)
- ASC: Accuracy, macro-F1, classification report
"""

import logging
from typing import Dict, List

import torch
from seqeval.metrics import (
    classification_report as seq_classification_report,
    f1_score as seq_f1_score,
    precision_score as seq_precision_score,
    recall_score as seq_recall_score,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

ID2LABEL_ATE = {0: "O", 1: "B-ASP", 2: "I-ASP"}
ID2LABEL_ASC = {0: "positive", 1: "neutral", 2: "negative"}


def compute_ate_metrics(
    all_preds: List[List[int]], all_labels: List[List[int]]
) -> Dict[str, float]:
    """Compute seqeval metrics for ATE predictions.

    Args:
        all_preds:  List of predicted label-id sequences per sentence.
        all_labels: List of gold label-id sequences per sentence.

    Returns:
        Dict with precision, recall, f1.
    """
    pred_tags = [
        [ID2LABEL_ATE.get(p, "O") for p, l in zip(ps, ls) if l != -100]
        for ps, ls in zip(all_preds, all_labels)
    ]
    gold_tags = [
        [ID2LABEL_ATE.get(l, "O") for l in ls if l != -100]
        for ls in all_labels
    ]

    precision = seq_precision_score(gold_tags, pred_tags)
    recall = seq_recall_score(gold_tags, pred_tags)
    f1 = seq_f1_score(gold_tags, pred_tags)

    report = seq_classification_report(gold_tags, pred_tags)
    logger.info("ATE Classification Report:\n%s", report)

    return {
        "ate_precision": precision,
        "ate_recall": recall,
        "ate_f1": f1,
    }


def evaluate_ate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Run full ATE evaluation on a dataloader."""
    model.eval()
    all_preds: List[List[int]] = []
    all_labels: List[List[int]] = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs["logits"], dim=-1)

            for i in range(preds.size(0)):
                all_preds.append(preds[i].cpu().tolist())
                all_labels.append(batch["labels"][i].cpu().tolist())

    return compute_ate_metrics(all_preds, all_labels)


def evaluate_asc(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Run full ASC evaluation on a dataloader."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs["logits"], dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(
        all_labels,
        all_preds,
        target_names=["positive", "neutral", "negative"],
    )
    logger.info("ASC Classification Report:\n%s", report)

    return {
        "asc_accuracy": acc,
        "asc_macro_f1": macro_f1,
    }
