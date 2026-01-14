"""Utility helpers for Task A (SVM)."""
# pylint: disable=invalid-name,duplicate-code

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn import metrics


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path) -> None:
    """Create a directory path if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_json(data: Dict, path: Path) -> None:
    """Serialize a dictionary to JSON on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def format_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute accuracy/precision/recall/F1 with rounding."""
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
    """Return a UTC timestamp string for file names."""
    return datetime.utcnow().strftime("%m%d%H%M%S")


def summarize_dataset_shapes(
    train: Tuple[np.ndarray, np.ndarray],
    val: Tuple[np.ndarray, np.ndarray],
    test: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, int]:
    """Summarize sample counts for train/val/test splits."""
    x_train, _ = train
    x_val, _ = val
    x_test, _ = test
    return {
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
    }


def confusion_matrix_counts(y_true: np.ndarray, y_pred: np.ndarray):
    """Return raw confusion matrix counts as a list."""
    cm = metrics.confusion_matrix(y_true, y_pred)
    return cm.tolist()
