"""
Download and prepare datasets for ABSA training and evaluation.

Datasets:
  - SemEval 2014 Task 4 (Restaurants & Laptops) — JSON, embedded in repo
  - Amazon Reviews — real-world product reviews for inference / testing
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────
# SemEval 2014 Task 4  (JSON files in data/semeval2014/)
# ────────────────────────────────────────────────────────────

def load_semeval2014(data_dir: str) -> List[Dict]:
    """Load SemEval-2014 Task 4 from local JSON files.

    Each JSON file is a list of records:
      { text, aspects: [{ term, from, to, polarity }] }
    """
    data_dir = Path(data_dir)
    all_records: List[Dict] = []

    for json_file in sorted(data_dir.glob("*.json")):
        with open(json_file, encoding="utf-8") as f:
            records = json.load(f)
        logger.info("Loaded %d sentences from %s", len(records), json_file.name)
        all_records.extend(records)

    logger.info("Total SemEval records: %d", len(all_records))
    return all_records


def prepare_semeval_data(
    data_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load SemEval JSON and build DataFrames ready for training.

    Returns (ate_df, asc_df):
      ate_df — one row per sentence with BIO tags
      asc_df — one row per (sentence, aspect) pair with polarity label
    """
    all_records = load_semeval2014(data_dir)

    # ── Build ATE data (BIO tagging) ──────────────────────
    ate_rows: List[Dict] = []
    for rec in all_records:
        text = rec["text"]
        words = text.split()
        char_to_word = {}
        pos = 0
        for wi, w in enumerate(words):
            for j in range(len(w)):
                char_to_word[pos + j] = wi
            pos += len(w) + 1

        tags = ["O"] * len(words)
        for asp in rec["aspects"]:
            indices = sorted(set(
                char_to_word[c]
                for c in range(asp["from"], asp["to"])
                if c in char_to_word
            ))
            if indices:
                tags[indices[0]] = "B-ASP"
                for wi in indices[1:]:
                    tags[wi] = "I-ASP"

        ate_rows.append({"text": text, "words": words, "tags": tags})

    # ── Build ASC data ────────────────────────────────────
    asc_rows: List[Dict] = []
    for rec in all_records:
        for asp in rec["aspects"]:
            if asp["polarity"] == "conflict":
                continue
            asc_rows.append(
                {
                    "text": rec["text"],
                    "aspect": asp["term"],
                    "polarity": asp["polarity"],
                }
            )

    ate_df = pd.DataFrame(ate_rows)
    asc_df = pd.DataFrame(asc_rows)
    logger.info("ATE samples: %d | ASC samples: %d", len(ate_df), len(asc_df))
    return ate_df, asc_df


# ────────────────────────────────────────────────────────────
# Amazon Reviews
# ────────────────────────────────────────────────────────────

def download_amazon_reviews(
    output_dir: str,
    dataset_name: str = "McAuley-Lab/Amazon-Reviews-2023",
    category: str = "All_Beauty",
    max_samples: int = 5000,
) -> pd.DataFrame:
    """Download Amazon Reviews from HuggingFace datasets.

    Returns a DataFrame with columns: text, rating, title, product_id.
    """
    from datasets import load_dataset

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_file = output_dir / f"amazon_{category}_{max_samples}.parquet"
    if cache_file.exists():
        logger.info("Loading cached Amazon reviews: %s", cache_file)
        return pd.read_parquet(cache_file)

    logger.info(
        "Downloading Amazon Reviews: %s / %s (max %d) …",
        dataset_name,
        category,
        max_samples,
    )
    try:
        ds = load_dataset(dataset_name, category, split="full", trust_remote_code=True)
    except Exception:
        # Fallback: try streaming
        ds = load_dataset(
            dataset_name, category, split="full",
            streaming=True, trust_remote_code=True,
        )
        rows = []
        for i, sample in enumerate(ds):
            if i >= max_samples:
                break
            rows.append(sample)
        ds = rows

    if isinstance(ds, list):
        df = pd.DataFrame(ds)
    else:
        if len(ds) > max_samples:
            ds = ds.shuffle(seed=42).select(range(max_samples))
        df = ds.to_pandas()

    # Normalise column names
    rename_map = {}
    for col in df.columns:
        cl = col.lower()
        if "text" in cl or "body" in cl or "review" in cl:
            rename_map[col] = "text"
        elif "rating" in cl or "score" in cl or "star" in cl:
            rename_map[col] = "rating"
        elif "title" in cl or "summary" in cl:
            rename_map[col] = "title"
        elif "asin" in cl or "product" in cl:
            rename_map[col] = "product_id"
    df = df.rename(columns=rename_map)

    # Keep only rows with text
    if "text" in df.columns:
        df = df[df["text"].notna() & (df["text"].str.len() > 10)]

    df = df.head(max_samples).reset_index(drop=True)
    df.to_parquet(cache_file, index=False)
    logger.info("Saved %d Amazon reviews → %s", len(df), cache_file)
    return df
