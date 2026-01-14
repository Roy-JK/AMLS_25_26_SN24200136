"""Training and evaluation loop for Task B CNN experiments."""
# pylint: disable=invalid-name,duplicate-code

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import torch
import numpy as np
from torch import nn
from sklearn import metrics
from sklearn.metrics import ConfusionMatrixDisplay

from .B_data import get_dataloaders
from .B_models import build_model
from .B_utils import (
    confusion_matrix_counts,
    ensure_dir,
    format_metrics,
    save_json,
    set_global_seed,
    timestamp_now,
)


def _get_device(device_name: str) -> torch.device:
    """Resolve a torch device, falling back to CPU if unavailable."""
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_name)
    return torch.device("cpu")


def _build_optimizer(name: str, params, lr: float):
    """Instantiate an optimizer by name."""
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(f"Unsupported optimizer: {name}")


def _train_one_epoch(  # pylint: disable=too-many-locals
    model, loader, criterion, optimizer, device
) -> Tuple[float, float]:
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.squeeze().long().to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def _evaluate(  # pylint: disable=too-many-locals
    model, loader, criterion, device
) -> Tuple[float, float, list, list]:
    """Evaluate model on a loader and return loss, accuracy, preds, labels."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.squeeze().long().to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, all_preds, all_labels


def _plot_curves(history: Dict, output_dir: Path) -> None:
    """Plot and save loss/accuracy curves."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png")
    plt.close()


def _plot_confusion_matrices(
    y_true_pred: Dict[str, Dict[str, list]],
    output_dir: Path,
    labels=None,
) -> None:
    """Plot raw and normalized confusion matrices per split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = labels or [0, 1]
    label_names = {0: "malignant (0)", 1: "non-malignant (1)"}
    display_labels = [label_names.get(int(l), str(l)) for l in labels]
    for split, pairs in y_true_pred.items():
        y_true = pairs["true"]
        y_pred = pairs["pred"]
        cm = metrics.confusion_matrix(y_true, y_pred, labels=labels)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
        disp.plot(cmap="Blues", colorbar=False, values_format="d")
        plt.title(f"{split.capitalize()} Confusion Matrix")
        plt.tight_layout()
        plt.savefig(output_dir / f"{split}_confusion_matrix.png")
        plt.close()

        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_norm, row_sums, out=np.zeros_like(cm_norm), where=row_sums != 0)
        disp_norm = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=display_labels)
        disp_norm.plot(cmap="Blues", colorbar=False, values_format=".2f")
        plt.title(f"{split.capitalize()} Confusion Matrix (Normalized)")
        plt.tight_layout()
        plt.savefig(output_dir / f"{split}_confusion_matrix_norm.png")
        plt.close()


def run_experiment(config: Dict, project_root: Path, config_path: Path) -> None:
    """Train and evaluate the Task B CNN according to config."""
    # pylint: disable=too-many-locals,too-many-statements
    print("[INFO][B] Starting CNN experiment...", flush=True)
    set_global_seed(int(config.get("random_seed", 42)))
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    output_cfg = config.get("output", {})

    device = _get_device(config.get("device", "cpu"))

    experiment_name = config.get("experiment_name", "cnn_experiment")
    results_root = project_root / "B" / output_cfg.get("results_dir", "B_results")
    run_id = f"{experiment_name}_{timestamp_now()}"
    results_dir = results_root / run_id
    ensure_dir(results_dir)

    dataset_root = (
        config_path.parent / data_cfg.get("dataset_root", "../Datasets/BreastMNIST")
    ).resolve()
    print(f"[INFO][B] Preparing dataloaders from {dataset_root}", flush=True)
    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_root=dataset_root,
        batch_size=int(data_cfg.get("batch_size", 32)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        subset_ratio=float(data_cfg.get("subset_ratio", 1.0)),
        aug_cfg=data_cfg.get("augmentation", {}),
        seed=int(config.get("random_seed", 42)),
    )

    model = build_model(model_cfg.get("name", "SimpleCNN"), model_cfg.get("params", {}))
    model = model.to(device)
    print(f"[INFO][B] Model: {model_cfg.get('name', 'SimpleCNN')} on {device}", flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(
        train_cfg.get("optimizer", "Adam"),
        model.parameters(),
        float(train_cfg.get("learning_rate", 0.001)),
    )

    epochs = int(train_cfg.get("epochs", 10))
    early_cfg = train_cfg.get("early_stopping", {})
    es_enabled = early_cfg.get("enabled", False)
    patience = int(early_cfg.get("patience", 5))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, epochs + 1):
        print(f"[INFO][B] Epoch {epoch}/{epochs}", flush=True)
        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = _evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = model.state_dict()
            wait = 0
        else:
            wait += 1

        if es_enabled and wait >= patience:
            print("[INFO][B] Early stopping triggered.", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_loss, train_acc, train_preds, train_labels = _evaluate(
        model, train_loader, criterion, device
    )
    val_loss, val_acc, val_preds, val_labels = _evaluate(
        model, val_loader, criterion, device
    )
    test_loss, _test_acc, test_preds, test_labels = _evaluate(  # pylint: disable=unused-variable
        model, test_loader, criterion, device
    )

    metrics_payload = {
        "project_name": config.get("project_name"),
        "experiment_name": experiment_name,
        "timestamp": timestamp_now(),
        "config_path": str(config_path),
        "dataset_root": str(dataset_root),
        "device": str(device),
        "best_epoch": best_epoch,
        "config": config,
        "metrics": {
            "train": format_metrics(train_labels, train_preds),
            "val": format_metrics(val_labels, val_preds),
            "test": format_metrics(test_labels, test_preds),
        },
        "loss": {
            "train": round(float(train_loss), 4),
            "val": round(float(val_loss), 4),
            "test": round(float(test_loss), 4),
        },
        "confusion_matrix": {
            "train": confusion_matrix_counts(train_labels, train_preds),
            "val": confusion_matrix_counts(val_labels, val_preds),
            "test": confusion_matrix_counts(test_labels, test_preds),
        },
    }

    metrics_path = results_dir / "metrics.json"
    save_json(metrics_payload, metrics_path)

    _plot_curves(history, results_dir)
    _plot_confusion_matrices(
        {
            "train": {"true": train_labels, "pred": train_preds},
            "val": {"true": val_labels, "pred": val_preds},
            "test": {"true": test_labels, "pred": test_preds},
        },
        results_dir,
        labels=[0, 1],
    )

    if output_cfg.get("save_checkpoint", False):
        ckpt_path = results_dir / "best_model.pt"
        torch.save(best_state if best_state is not None else model.state_dict(), ckpt_path)
        print(f"[INFO][B] Best checkpoint saved to {ckpt_path}", flush=True)

    print("[INFO][B] Experiment completed.", flush=True)
