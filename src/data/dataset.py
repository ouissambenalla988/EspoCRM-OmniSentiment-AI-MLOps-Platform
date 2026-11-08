"""
PyTorch Datasets for Aspect-Based Sentiment Analysis.

- ATEDataset : token-classification (BIO) for Aspect Term Extraction
- ASCDataset : sentence-pair classification for Aspect Sentiment Classification
"""

from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast


# ────────────────────────────────────────────────────────────
# Aspect Term Extraction Dataset (token classification)
# ────────────────────────────────────────────────────────────

class ATEDataset(Dataset):
    """Token-classification dataset for aspect-term extraction.

    Each sample is a tokenised sentence with aligned BIO labels:
        O = 0, B-ASP = 1, I-ASP = 2
    """

    LABEL2ID = {"O": 0, "B-ASP": 1, "I-ASP": 2}
    ID2LABEL = {v: k for k, v in LABEL2ID.items()}

    def __init__(
        self,
        words_list: List[List[str]],
        tags_list: List[List[str]],
        tokenizer: PreTrainedTokenizerFast,
        max_length: int = 128,
    ):
        self.words_list = words_list
        self.tags_list = tags_list
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.words_list)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        words = self.words_list[idx]
        tags = self.tags_list[idx]

        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Align labels with sub-word tokens
        word_ids = encoding.word_ids(batch_index=0)
        label_ids: List[int] = []
        prev_word_id: Optional[int] = None

        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)  # special tokens
            elif word_id != prev_word_id:
                label_ids.append(self.LABEL2ID.get(tags[word_id], 0))
            else:
                # Sub-word continuation → inherit I-tag or O
                orig = self.LABEL2ID.get(tags[word_id], 0)
                label_ids.append(orig if orig == 2 else (2 if orig == 1 else 0))
            prev_word_id = word_id

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }


# ────────────────────────────────────────────────────────────
# Aspect Sentiment Classification Dataset
# ────────────────────────────────────────────────────────────

class ASCDataset(Dataset):
    """Sentence-pair classification for aspect-sentiment polarity.

    Input format:  [CLS] review_text [SEP] aspect_term [SEP]
    Labels:        positive=0, neutral=1, negative=2
    """

    LABEL2ID = {"positive": 0, "neutral": 1, "negative": 2}
    ID2LABEL = {v: k for k, v in LABEL2ID.items()}

    def __init__(
        self,
        texts: List[str],
        aspects: List[str],
        polarities: List[str],
        tokenizer: PreTrainedTokenizerFast,
        max_length: int = 128,
    ):
        self.texts = texts
        self.aspects = aspects
        self.polarities = polarities
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            self.aspects[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        label = self.LABEL2ID.get(self.polarities[idx], 1)

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }
