import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn import metrics


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def format_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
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
    return datetime.utcnow().strftime("%m%d%H%M%S")


def summarize_dataset_shapes(
    train: Tuple[np.ndarray, np.ndarray],
    val: Tuple[np.ndarray, np.ndarray],
    test: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, int]:
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    return {
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
    }


def confusion_matrix_counts(y_true: np.ndarray, y_pred: np.ndarray):
    cm = metrics.confusion_matrix(y_true, y_pred)
    return cm.tolist()
