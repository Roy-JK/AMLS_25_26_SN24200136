"""Utility helpers for Task B (CNN)."""
# pylint: disable=invalid-name,duplicate-code

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn import metrics


def set_global_seed(seed: int) -> None:
    """Seed random, NumPy, and Torch (CPU/GPU) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: Path) -> None:
    """Create a directory path if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_json(data: Dict, path: Path) -> None:
    """Serialize a dictionary to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def format_metrics(y_true, y_pred) -> Dict[str, float]:
    """Compute accuracy/precision/recall/F1 metrics rounded to 2 decimals."""
    acc = metrics.accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": round(float(acc), 2),
        "precision": round(float(precision), 2),
        "recall": round(float(recall), 2),
        "f1": round(float(f1), 2),
    }


def timestamp_now() -> str:
    """Return a UTC timestamp string for naming artifacts."""
    return datetime.utcnow().strftime("%m%d%H%M%S")


def confusion_matrix_counts(y_true, y_pred):
    """Return confusion matrix counts as list of lists."""
    cm = metrics.confusion_matrix(y_true, y_pred)
    return cm.tolist()
