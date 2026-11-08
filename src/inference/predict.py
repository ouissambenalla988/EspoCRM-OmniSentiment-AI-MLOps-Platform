"""
Full ABSA inference pipeline.

Pipeline:
  1. ATE model extracts aspect terms from text
  2. ASC model classifies sentiment per aspect

Usage:
    pipeline = ABSAPipeline.from_mlflow(ate_model_uri, asc_model_uri)
    results  = pipeline.predict("The battery life is great but the screen is poor.")
    # → [{"aspect": "battery life", "sentiment": "positive", "confidence": 0.95},
    #     {"aspect": "screen",       "sentiment": "negative", "confidence": 0.91}]
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from transformers import DistilBertTokenizerFast

logger = logging.getLogger(__name__)


@dataclass
class AspectResult:
    aspect: str
    sentiment: str
    confidence: float


class ABSAPipeline:
    """End-to-end Aspect-Based Sentiment Analysis pipeline."""

    ID2LABEL_ATE = {0: "O", 1: "B-ASP", 2: "I-ASP"}
    ID2LABEL_ASC = {0: "positive", 1: "neutral", 2: "negative"}

    def __init__(
        self,
        ate_model: torch.nn.Module,
        asc_model: torch.nn.Module,
        tokenizer: DistilBertTokenizerFast,
        device: Optional[torch.device] = None,
        max_length: int = 128,
    ):
        self.device = device or torch.device("cpu")
        self.ate_model = ate_model.to(self.device).eval()
        self.asc_model = asc_model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length

    # ── Aspect Term Extraction ────────────────────────────
    def extract_aspects(self, text: str) -> List[str]:
        """Extract aspect terms from text using the ATE model."""
        words = text.split()
        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.ate_model(**encoding)
        preds = torch.argmax(outputs["logits"], dim=-1).squeeze(0)

        # Map sub-word predictions back to words
        word_ids = encoding.get("word_ids", None)
        if word_ids is None:
            # Rebuild from tokenizer
            word_ids_list = self.tokenizer(
                words, is_split_into_words=True, return_offsets_mapping=False,
            ).word_ids()
        else:
            word_ids_list = word_ids

        # DistilBertTokenizerFast: use encoding.word_ids()
        try:
            word_ids_list = self.tokenizer(
                words, is_split_into_words=True,
            ).word_ids()
        except Exception:
            pass

        word_preds = {}
        if word_ids_list:
            for token_idx, word_id in enumerate(word_ids_list):
                if word_id is not None and word_id not in word_preds:
                    if token_idx < len(preds):
                        word_preds[word_id] = preds[token_idx].item()

        # Extract aspect spans
        aspects: List[str] = []
        current_aspect_words: List[str] = []

        for i, word in enumerate(words):
            pred = word_preds.get(i, 0)
            label = self.ID2LABEL_ATE.get(pred, "O")

            if label == "B-ASP":
                if current_aspect_words:
                    aspects.append(" ".join(current_aspect_words))
                current_aspect_words = [word]
            elif label == "I-ASP" and current_aspect_words:
                current_aspect_words.append(word)
            else:
                if current_aspect_words:
                    aspects.append(" ".join(current_aspect_words))
                    current_aspect_words = []

        if current_aspect_words:
            aspects.append(" ".join(current_aspect_words))

        return aspects

    # ── Aspect Sentiment Classification ───────────────────
    def classify_sentiment(self, text: str, aspect: str) -> tuple:
        """Classify sentiment for a given aspect in the text.

        Returns (label, confidence).
        """
        encoding = self.tokenizer(
            text,
            aspect,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.asc_model(**encoding)
        probs = torch.softmax(outputs["logits"], dim=-1).squeeze(0)
        pred_id = torch.argmax(probs).item()

        return self.ID2LABEL_ASC[pred_id], probs[pred_id].item()

    # ── Full Pipeline ─────────────────────────────────────
    def predict(self, text: str) -> List[Dict]:
        """Run full ABSA: extract all aspects and classify each sentiment.

        Returns a list of dicts: { aspect, sentiment, confidence }
        """
        aspects = self.extract_aspects(text)
        results: List[Dict] = []

        for aspect in aspects:
            sentiment, confidence = self.classify_sentiment(text, aspect)
            results.append(
                {
                    "aspect": aspect,
                    "sentiment": sentiment,
                    "confidence": round(confidence, 4),
                }
            )

        return results

    def predict_batch(self, texts: List[str]) -> List[List[Dict]]:
        """Run ABSA on a batch of texts."""
        return [self.predict(text) for text in texts]

    # ── Load from MLflow ──────────────────────────────────
    @classmethod
    def from_mlflow(
        cls,
        ate_model_uri: str,
        asc_model_uri: str,
        tokenizer_name: str = "distilbert-base-uncased",
        device: Optional[torch.device] = None,
    ) -> "ABSAPipeline":
        """Load models from MLflow model registry.

        Args:
            ate_model_uri: e.g. "models:/absa-ate-distilbert/Production"
            asc_model_uri: e.g. "models:/absa-asc-distilbert/Production"
        """
        import mlflow.pytorch

        ate_model = mlflow.pytorch.load_model(ate_model_uri)
        asc_model = mlflow.pytorch.load_model(asc_model_uri)
        tokenizer = DistilBertTokenizerFast.from_pretrained(tokenizer_name)

        return cls(ate_model, asc_model, tokenizer, device)
