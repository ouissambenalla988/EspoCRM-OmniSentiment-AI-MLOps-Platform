"""
Service ABSA : Aspect-Based Sentiment Analysis avec DistilBERT custom.
Charge les modeles ATE/ASC directement avec torch.load() (pas de pipeline HF).
"""
import os
import re
import json
import time
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DistilBertConfig, DistilBertModel, AutoTokenizer
from prometheus_client import Histogram, Counter, Gauge

log = logging.getLogger(__name__)

LOCAL_MODEL_DIR = os.getenv("HF_HOME", "/app/models")
ATE_DIR = os.path.join(LOCAL_MODEL_DIR, "ate")
ASC_DIR = os.path.join(LOCAL_MODEL_DIR, "asc")

INFERENCE_LATENCY = Histogram(
    "absa_inference_seconds",
    "Temps d'inference ABSA par requete",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
)
ATE_LATENCY = Histogram(
    "absa_ate_seconds",
    "Temps d'inference ATE seul",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
)
ASC_LATENCY = Histogram(
    "absa_asc_seconds",
    "Temps d'inference ASC seul",
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
)
ASPECTS_EXTRACTED = Counter(
    "absa_aspects_total",
    "Nombre total d'aspects extraits",
    ["sentiment"],
)
REQUESTS_TOTAL = Counter(
    "absa_requests_total",
    "Nombre total de requetes d'analyse",
)
MODEL_LOADED = Gauge(
    "absa_model_loaded",
    "1 si les modeles sont charges, 0 sinon",
)

ID2LABEL_ATE = {0: "O", 1: "B-ASP", 2: "I-ASP"}
ID2LABEL_ASC = {0: "positive", 1: "neutral", 2: "negative"}


class ATEModel(nn.Module):
    def __init__(self, config, num_labels=3, dropout=0.2):
        super().__init__()
        self.num_labels = num_labels
        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.dim, num_labels)

    def forward(self, input_ids, attention_mask, **kwargs):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(out.last_hidden_state))


class ASCModel(nn.Module):
    def __init__(self, config, num_labels=3, dropout=0.2):
        super().__init__()
        self.num_labels = num_labels
        self.distilbert = DistilBertModel(config)
        self.pre_classifier = nn.Linear(config.dim, config.dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.dim, num_labels)

    def forward(self, input_ids, attention_mask, **kwargs):
        out = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls_out = out.last_hidden_state[:, 0]
        pooled = self.dropout(torch.relu(self.pre_classifier(cls_out)))
        return self.classifier(pooled)


_tokenizer = None
_ate_model = None
_asc_model = None


def _find_weights(model_dir):
    for name in ("pytorch_model.bin", "pytorch_model.pt", "model.bin"):
        p = os.path.join(model_dir, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"No weights file found in {model_dir}")


def _load_dropout(model_dir):
    cfg_path = os.path.join(model_dir, "model_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            return json.load(f).get("dropout", 0.2)
    return 0.2


def load_models():
    global _tokenizer, _ate_model, _asc_model

    log.info("Loading tokenizer from %s", ATE_DIR)
    _tokenizer = AutoTokenizer.from_pretrained(ATE_DIR, local_files_only=True)

    log.info("Loading ATE model from %s", ATE_DIR)
    ate_config = DistilBertConfig.from_pretrained(ATE_DIR)
    _ate_model = ATEModel(ate_config, num_labels=3, dropout=_load_dropout(ATE_DIR))
    sd = torch.load(_find_weights(ATE_DIR), map_location="cpu", weights_only=False)
    _ate_model.load_state_dict(sd)
    _ate_model.eval()
    log.info("ATE model loaded (%s)", _find_weights(ATE_DIR))

    log.info("Loading ASC model from %s", ASC_DIR)
    asc_config = DistilBertConfig.from_pretrained(ASC_DIR)
    _asc_model = ASCModel(asc_config, num_labels=3, dropout=_load_dropout(ASC_DIR))
    sd = torch.load(_find_weights(ASC_DIR), map_location="cpu", weights_only=False)
    _asc_model.load_state_dict(sd)
    _asc_model.eval()
    log.info("ASC model loaded (%s)", _find_weights(ASC_DIR))

    MODEL_LOADED.set(1)
    log.info("ABSA models ready.")


def _extract_aspects(sentence):
    words = sentence.split()
    enc = _tokenizer(words, is_split_into_words=True, padding="max_length",
                     truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = _ate_model(input_ids=enc["input_ids"],
                            attention_mask=enc["attention_mask"])
        preds = torch.argmax(logits, dim=-1)[0].cpu().tolist()

    wids = _tokenizer(words, is_split_into_words=True, padding="max_length",
                      truncation=True, max_length=128).word_ids(0)
    aspects, current, prev = [], [], None
    for tidx, wid in enumerate(wids):
        if wid is None or wid == prev:
            prev = wid
            continue
        label = ID2LABEL_ATE.get(preds[tidx], "O")
        if label == "B-ASP":
            if current:
                aspects.append(" ".join(current))
            current = [words[wid]]
        elif label == "I-ASP" and current:
            current.append(words[wid])
        else:
            if current:
                aspects.append(" ".join(current))
            current = []
        prev = wid
    if current:
        aspects.append(" ".join(current))
    return [a.strip(".,!?;:") for a in aspects if a.strip(".,!?;:")]


def _classify_sentiment(sentence, aspect):
    enc = _tokenizer(sentence, aspect, padding="max_length", truncation=True,
                     max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = _asc_model(input_ids=enc["input_ids"],
                            attention_mask=enc["attention_mask"])
        probs = F.softmax(logits, dim=-1)[0]
    pid = torch.argmax(probs).item()
    return ID2LABEL_ASC[pid], round(probs[pid].item(), 4)


def analyze_text(text: str) -> list[dict]:
    results, seen = [], set()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        sentences = [text]

    for sentence in sentences:
        t0 = time.perf_counter()
        aspects = _extract_aspects(sentence)
        ATE_LATENCY.observe(time.perf_counter() - t0)

        for aspect in aspects:
            if (sentence, aspect.lower()) in seen:
                continue
            seen.add((sentence, aspect.lower()))

            t1 = time.perf_counter()
            sentiment, confidence = _classify_sentiment(sentence, aspect)
            ASC_LATENCY.observe(time.perf_counter() - t1)

            ASPECTS_EXTRACTED.labels(sentiment=sentiment).inc()
            results.append({
                "aspect": aspect,
                "sentiment": sentiment,
                "confidence": confidence,
                "sentence": sentence,
            })

    return results


def analyze_review(text: str) -> dict:
    REQUESTS_TOTAL.inc()
    start = time.perf_counter()
    aspects = analyze_text(text)
    duration = time.perf_counter() - start
    INFERENCE_LATENCY.observe(duration)
    return {
        "text": text,
        "aspects": aspects,
        "inference_time_ms": round(duration * 1000, 2),
    }
