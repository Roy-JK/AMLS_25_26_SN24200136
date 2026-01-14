"""Training and evaluation loop for Task A SVM experiments."""
# pylint: disable=invalid-name,duplicate-code

import copy
from pathlib import Path
from typing import Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics
from sklearn.model_selection import learning_curve
from sklearn.metrics import ConfusionMatrixDisplay

from .A_data import load_breastmnist_numpy
from .A_features import build_pipeline
from .A_utils import (
    confusion_matrix_counts,
    ensure_dir,
    format_metrics,
    save_json,
    set_global_seed,
    summarize_dataset_shapes,
    timestamp_now,
)


CV_FOLDS = 5
TRAIN_SIZES = np.linspace(0.1, 1.0, 5)


def compute_learning_curve(
    estimator,
    x_train: np.ndarray,
    y_train: np.ndarray,
):
    """Compute cross-validated learning curves for an estimator."""
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        x_train,
        y_train,
        cv=CV_FOLDS,
        train_sizes=TRAIN_SIZES,
        n_jobs=-1,
        shuffle=True,
    )
    return {
        "train_sizes": train_sizes,
        "train_scores": train_scores,
        "val_scores": val_scores,
        "train_mean": np.mean(train_scores, axis=1),
        "train_std": np.std(train_scores, axis=1),
        "val_mean": np.mean(val_scores, axis=1),
        "val_std": np.std(val_scores, axis=1),
    }


def plot_learning_curve(curve_data, output_path: Path) -> None:
    """Plot and save a learning curve figure."""
    plt.figure(figsize=(8, 5))
    plt.plot(curve_data["train_sizes"], curve_data["train_mean"], "o-", label="Train Score")
    plt.plot(curve_data["train_sizes"], curve_data["val_mean"], "o-", label="Validation Score")
    plt.fill_between(
        curve_data["train_sizes"],
        curve_data["train_mean"] - curve_data["train_std"],
        curve_data["train_mean"] + curve_data["train_std"],
        alpha=0.15,
        color="C0",
    )
    plt.fill_between(
        curve_data["train_sizes"],
        curve_data["val_mean"] - curve_data["val_std"],
        curve_data["val_mean"] + curve_data["val_std"],
        alpha=0.15,
        color="C1",
    )
    plt.xlabel("Training Samples")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve (SVM)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_confusion_matrices(
    y_true_pred: Dict[str, Dict[str, np.ndarray]],
    output_dir: Path,
    labels=None,
) -> None:
    """Plot raw and normalized confusion matrices for each split."""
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
    """Train and evaluate the Task A SVM pipeline according to config."""
    # pylint: disable=too-many-locals,too-many-statements
    print("[INFO][A] Starting SVM experiment...", flush=True)
    set_global_seed(int(config.get("random_seed", 42)))
    data_cfg = config.get("data", {})
    features_cfg = copy.deepcopy(config.get("features", {}))
    model_cfg = config.get("model", {})
    output_cfg = config.get("output", {})

    experiment_name = config.get("experiment_name", "svm_experiment")
    results_root = project_root / "A" / output_cfg.get("results_dir", "A_results")
    run_id = f"{experiment_name}_{timestamp_now()}"
    results_dir = results_root / run_id
    ensure_dir(results_dir)

    dataset_root = (
        config_path.parent / data_cfg.get("dataset_root", "../Datasets/BreastMNIST")
    ).resolve()
    print(f"[INFO][A] Loading BreastMNIST from {dataset_root}", flush=True)
    x_train, y_train, x_val, y_val, x_test, y_test = load_breastmnist_numpy(
        dataset_root=dataset_root,
        subset_ratio=float(data_cfg.get("subset_ratio", 1.0)),
        seed=int(config.get("random_seed", 42)),
        aug_cfg=data_cfg.get("augmentation", {}),
    )

    # Adjust PCA components to avoid exceeding min(n_samples, n_features) in CV splits.
    if features_cfg.get("method") == "pca":
        params = features_cfg.get("params", {}) or {}
        requested = int(params.get("pca_n_components", 50))
        flat_dim = int(np.prod(x_train.shape[1:]))
        # learning_curve uses CV folds; estimate smallest training subset to bound PCA dims.
        min_subset = int(np.floor(TRAIN_SIZES.min() * (CV_FOLDS - 1) / CV_FOLDS * len(x_train)))
        min_train_subset = max(1, min_subset)
        max_allowed = max(1, min(min_train_subset, flat_dim))
        resolved_pca = max(1, min(requested, max_allowed))
        params["pca_n_components"] = resolved_pca
        features_cfg["params"] = params
    else:
        resolved_pca = None

    print("[INFO][A] Building pipeline and fitting...", flush=True)
    pipeline = build_pipeline(features_cfg, model_cfg)
    pipeline.fit(x_train, y_train)

    print("[INFO][A] Computing learning curve...", flush=True)
    curve_data = compute_learning_curve(pipeline, x_train, y_train)

    print("[INFO][A] Running predictions...", flush=True)
    train_pred = pipeline.predict(x_train)
    val_pred = pipeline.predict(x_val)
    test_pred = pipeline.predict(x_test)

    train_metrics = format_metrics(y_train, train_pred)
    val_metrics = format_metrics(y_val, val_pred)
    test_metrics = format_metrics(y_test, test_pred)

    metrics_payload = {
        "project_name": config.get("project_name"),
        "experiment_name": experiment_name,
        "timestamp": timestamp_now(),
        "config_path": str(config_path),
        "dataset_root": str(dataset_root),
        "config": config,
        "dataset_summary": summarize_dataset_shapes(
            (x_train, y_train), (x_val, y_val), (x_test, y_test)
        ),
        "metrics": {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        },
        "confusion_matrix": {
            "train": confusion_matrix_counts(y_train, train_pred),
            "val": confusion_matrix_counts(y_val, val_pred),
            "test": confusion_matrix_counts(y_test, test_pred),
        },
        "feature_info": {
            "method": features_cfg.get("method"),
            "scaling": features_cfg.get("scaling"),
            "resolved_pca_n_components": resolved_pca,
        },
        "learning_curve": {
            "train_sizes": curve_data["train_sizes"].tolist(),
            "train_mean": curve_data["train_mean"].round(4).tolist(),
            "train_std": curve_data["train_std"].round(4).tolist(),
            "val_mean": curve_data["val_mean"].round(4).tolist(),
            "val_std": curve_data["val_std"].round(4).tolist(),
        },
    }

    metrics_path = results_dir / "metrics.json"
    save_json(metrics_payload, metrics_path)

    lc_path = results_dir / "learning_curve.png"
    print(f"[INFO][A] Saving learning curve to {lc_path}", flush=True)
    plot_learning_curve(curve_data, lc_path)

    print(f"[INFO][A] Saving confusion matrices to {results_dir}", flush=True)
    plot_confusion_matrices(
        {
            "train": {"true": y_train, "pred": train_pred},
            "val": {"true": y_val, "pred": val_pred},
            "test": {"true": y_test, "pred": test_pred},
        },
        results_dir,
        labels=[0, 1],
    )

    if output_cfg.get("save_model", False):
        model_path = results_dir / "svm_pipeline.joblib"
        joblib.dump(pipeline, model_path)
        print(f"[INFO][A] Model saved to {model_path}", flush=True)

    print("[INFO][A] Experiment completed.", flush=True)
