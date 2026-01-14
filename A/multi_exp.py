"""Batch experiment runner and report artifact generator."""

import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import yaml
from PIL import Image
from medmnist import BreastMNIST
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

from A.A_trainer import run_experiment as run_a
from B.B_data import get_dataloaders
from B.B_models import build_model as build_b_model
from B.B_trainer import run_experiment as run_b

PROJECT_ROOT = Path(__file__).resolve().parent
REPORT_ROOT = PROJECT_ROOT / "Report" / "generated"
IMAGES_DIR = REPORT_ROOT / "images"
TABLES_DIR = REPORT_ROOT / "tables"
BASE_CONFIG_A = PROJECT_ROOT / "A" / "A_config.yaml"
BASE_CONFIG_B = PROJECT_ROOT / "B" / "B_config.yaml"

FIG = {
    "dataset_dist": "fig1_dataset_distribution.png",
    "a_learning_curve": "fig2_taskA_learning_curve.png",
    "a_cm_test": "fig3_taskA_confusion_matrix.png",
    "b_loss_curve": "fig4_taskB_loss_curve.png",
    "b_acc_curve": "fig5_taskB_accuracy_curve.png",
    "b_cm_test": "fig6_taskB_confusion_matrix.png",
    "a_ablation": "fig7_taskA_ablation.png",
    "b_ablation": "fig8_taskB_ablation.png",
    "cost_tradeoff": "fig9_cost_tradeoff.png",
    "sample_grid": "fig10_sample_grid.png",
    "roc": "fig11_roc_auc.png",
    "radar": "fig12_radar.png",
    "heatmap": "fig13_svm_heatmap.png",
    "feature_pipeline": "fig14_feature_pipeline.png",
    "pr_curve": "fig15_pr_curve.png",
    "b_subset": "fig16_taskB_subset_budget.png",
    "a_cm_test_norm": "fig17_taskA_confusion_matrix_norm.png",
    "b_cm_test_norm": "fig18_taskB_confusion_matrix_norm.png",
}


def ensure_dirs() -> None:
    """Create image and table output directories."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file into a Python dict."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(target: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge updates into a target dictionary."""
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            target[k] = deep_update(target[k], v)
        else:
            target[k] = v
    return target


def latest_run_dir(root: Path, prefix: str) -> Path:
    """Return the most recent run directory matching a prefix."""
    if not root.exists():
        raise FileNotFoundError(f"Results root not found: {root}")
    candidates = [p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not candidates:
        raise FileNotFoundError(f"No run dir starting with {prefix} under {root}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def dataset_overview() -> None:
    """Generate dataset distribution plot and sample grid."""
    ds_root = PROJECT_ROOT / "Datasets" / "BreastMNIST"
    ds = BreastMNIST(split="train", download=True, root=ds_root, transform=None)
    val_ds = BreastMNIST(split="val", download=True, root=ds_root, transform=None)
    test_ds = BreastMNIST(split="test", download=True, root=ds_root, transform=None)

    def series_counts(d):
        """Count labels for a split as a sorted Series."""
        s = pd.Series(d.labels.squeeze())
        return s.value_counts().sort_index()

    cnt_train = series_counts(ds)
    cnt_val = series_counts(val_ds)
    cnt_test = series_counts(test_ds)

    labels = cnt_train.index.tolist()
    x = range(len(labels))

    plt.figure(figsize=(6, 4))
    plt.bar([i - 0.2 for i in x], cnt_train.values, width=0.2, label="train")
    plt.bar(x, cnt_val.values, width=0.2, label="val")
    plt.bar([i + 0.2 for i in x], cnt_test.values, width=0.2, label="test")
    label_names = {0: "malignant (0)", 1: "non-malignant (1)"}
    xticks = [label_names.get(int(l), str(int(l))) for l in labels]
    plt.xticks(list(x), xticks)
    plt.xlabel("Class label")
    plt.ylabel("Count")
    plt.title("BreastMNIST label distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["dataset_dist"])
    plt.close()
    _sample_grid()


def _copy_if_exists(src: Path, dst: Path) -> None:
    """Copy file if present (no-op when missing)."""
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())


def _sample_grid() -> None:
    """Create a qualitative grid comparing raw vs augmented samples."""
    ds_root = PROJECT_ROOT / "Datasets" / "BreastMNIST"
    ds = BreastMNIST(split="train", download=True, root=ds_root, transform=None)

    benign = [img for img, label in zip(ds.imgs, ds.labels.squeeze()) if label == 1][:4]
    malignant = [img for img, label in zip(ds.imgs, ds.labels.squeeze()) if label == 0][:4]

    aug = T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
        ]
    )

    def to_tensor(img):
        """Apply augmentation pipeline and return numpy array."""
        if img.ndim == 2:
            pil = Image.fromarray(img.astype(np.uint8), mode="L")
        else:
            pil = Image.fromarray(img.squeeze().astype(np.uint8), mode="L")
        return aug(pil).squeeze().numpy()

    rows = [("benign", benign), ("malignant", malignant)]
    plt.figure(figsize=(8, 4))
    idx = 1
    for row_name, imgs in rows:
        for j, img in enumerate(imgs):
            # original
            plt.subplot(2, 8, idx)
            plt.imshow(img, cmap="gray")
            plt.axis("off")
            if j == 0:
                plt.ylabel(row_name, fontsize=9)
            idx += 1
            # augmented
            aug_img = to_tensor(img)
            plt.subplot(2, 8, idx)
            plt.imshow(aug_img, cmap="gray")
            plt.axis("off")
            if j == 0:
                plt.title("aug", fontsize=9)
            idx += 1
    plt.suptitle("BreastMNIST samples: raw (left) vs. augmented (right)", fontsize=10)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["sample_grid"])
    plt.close()


def run_task_a(
    base_cfg: Dict[str, Any], overrides: Dict[str, Any], study: str
) -> Dict[str, Any]:
    """Run a single Task A (SVM) experiment with overrides."""
    cfg = deepcopy(base_cfg)
    cfg = deep_update(cfg, overrides)
    cfg["experiment_name"] = cfg.get("experiment_name", "SVM")
    start = time.perf_counter()
    run_a(config=cfg, project_root=PROJECT_ROOT, config_path=BASE_CONFIG_A)
    duration = time.perf_counter() - start
    results_root = PROJECT_ROOT / "A" / cfg["output"].get("results_dir", "A_results")
    run_dir = latest_run_dir(results_root, cfg["experiment_name"])
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        return {
            "task": "A",
            "study": study,
            "run_dir": run_dir,
            "run_time_sec": round(float(duration), 3),
            "config": cfg,
            "metrics": json.load(f),
        }


def run_task_b(
    base_cfg: Dict[str, Any], overrides: Dict[str, Any], study: str
) -> Dict[str, Any]:
    """Run a single Task B (CNN) experiment with overrides."""
    cfg = deepcopy(base_cfg)
    cfg = deep_update(cfg, overrides)
    cfg["experiment_name"] = cfg.get("experiment_name", "CNN")
    start = time.perf_counter()
    run_b(config=cfg, project_root=PROJECT_ROOT, config_path=BASE_CONFIG_B)
    duration = time.perf_counter() - start
    results_root = PROJECT_ROOT / "B" / cfg["output"].get("results_dir", "B_results")
    run_dir = latest_run_dir(results_root, cfg["experiment_name"])
    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        return {
            "task": "B",
            "study": study,
            "run_dir": run_dir,
            "run_time_sec": round(float(duration), 3),
            "config": cfg,
            "metrics": json.load(f),
        }


def _count_b_params(model_name: str, params: Dict[str, Any]) -> int:
    """Count trainable parameters for a Task B model instance."""
    model = build_b_model(model_name, params)
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def collect_record(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten a run's metrics into row records for analysis."""
    task = run["task"]
    cfg = run["config"]
    metrics = run["metrics"]
    records = []
    for split, m in metrics.get("metrics", {}).items():
        row = {
            "task": task,
            "study": run.get("study"),
            "experiment_name": cfg.get("experiment_name"),
            "run_dir": str(run.get("run_dir")),
            "run_time_sec": run.get("run_time_sec"),
            "split": split,
            "accuracy": m.get("accuracy"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "loss": metrics.get("loss", {}).get(split) if metrics.get("loss") else None,
            "subset_ratio": cfg.get("data", {}).get("subset_ratio"),
        }
        if task == "A":
            row.update(
                {
                    "kernel": cfg.get("model", {}).get("kernel"),
                    "C": cfg.get("model", {}).get("C"),
                    "gamma": cfg.get("model", {}).get("gamma"),
                    "feature_method": cfg.get("features", {}).get("method"),
                    "pca_n": cfg.get("features", {}).get("params", {}).get("pca_n_components"),
                    "aug_enabled": cfg.get("data", {}).get("augmentation", {}).get("enabled"),
                }
            )
        if task == "B":
            model_name = cfg.get("model", {}).get("name")
            model_params = cfg.get("model", {}).get("params", {}) or {}
            row.update(
                {
                    "model": model_name,
                    "hidden_units": model_params.get("hidden_units"),
                    "param_count": _count_b_params(model_name, model_params),
                    "epochs": cfg.get("training", {}).get("epochs"),
                    "optimizer": cfg.get("training", {}).get("optimizer"),
                    "lr": cfg.get("training", {}).get("learning_rate"),
                    "aug_enabled": cfg.get("data", {}).get("augmentation", {}).get("enabled"),
                }
            )
        records.append(row)
    return records


def _plot_task_a_ablation(df_test: pd.DataFrame) -> None:
    """Plot Task A ablations for capacity, budget, and augmentation."""
    cap = df_test[(df_test["task"] == "A") & (df_test["study"] == "A_capacity")].copy()
    bud = df_test[(df_test["task"] == "A") & (df_test["study"] == "A_budget")].copy()
    aug = df_test[(df_test["task"] == "A") & (df_test["study"] == "A_augmentation")].copy()

    _fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    # Capacity: accuracy vs C
    if not cap.empty:
        cap = cap.sort_values("C")
        axes[0].plot(cap["C"], cap["accuracy"], marker="o")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("C (log scale)")
        axes[0].set_ylabel("Test accuracy")
        axes[0].set_title("(a) Model capacity (SVM C)")
        axes[0].grid(True, linestyle="--", alpha=0.5)

    # Budget: accuracy vs subset_ratio
    if not bud.empty:
        bud = bud.sort_values("subset_ratio")
        axes[1].plot(bud["subset_ratio"], bud["accuracy"], marker="o")
        axes[1].set_xlabel("subset_ratio")
        axes[1].set_ylabel("Test accuracy")
        axes[1].set_title("(b) Training budget (samples)")
        axes[1].grid(True, linestyle="--", alpha=0.5)

    # Augmentation: bar on/off
    if not aug.empty:
        grp = aug.groupby("aug_enabled")["accuracy"].mean().reset_index()
        grp["aug_enabled"] = grp["aug_enabled"].map({False: "off", True: "on"})
        axes[2].bar(grp["aug_enabled"], grp["accuracy"])
        axes[2].set_xlabel("augmentation")
        axes[2].set_ylabel("Test accuracy")
        axes[2].set_title("(c) Data augmentation")
        axes[2].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["a_ablation"])
    plt.close()


def _plot_task_b_ablation(df_test: pd.DataFrame) -> None:
    """Plot Task B ablations for capacity, epochs, and augmentation."""
    cap = df_test[(df_test["task"] == "B") & (df_test["study"] == "B_capacity")].copy()
    bud = df_test[(df_test["task"] == "B") & (df_test["study"] == "B_budget")].copy()
    aug = df_test[(df_test["task"] == "B") & (df_test["study"] == "B_augmentation")].copy()

    _fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    # Capacity: accuracy vs param_count (log)
    if not cap.empty:
        cap = cap.sort_values("param_count")
        axes[0].plot(cap["param_count"], cap["accuracy"], marker="o")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("#params (log scale)")
        axes[0].set_ylabel("Test accuracy")
        axes[0].set_title("(a) Model capacity (#params)")
        axes[0].grid(True, linestyle="--", alpha=0.5)

    # Budget: accuracy vs epochs
    if not bud.empty:
        bud = bud.sort_values("epochs")
        axes[1].plot(bud["epochs"], bud["accuracy"], marker="o")
        axes[1].set_xlabel("epochs")
        axes[1].set_ylabel("Test accuracy")
        axes[1].set_title("(b) Training budget (epochs)")
        axes[1].grid(True, linestyle="--", alpha=0.5)

    # Augmentation: bar on/off
    if not aug.empty:
        grp = aug.groupby("aug_enabled")["accuracy"].mean().reset_index()
        grp["aug_enabled"] = grp["aug_enabled"].map({False: "off", True: "on"})
        axes[2].bar(grp["aug_enabled"], grp["accuracy"])
        axes[2].set_xlabel("augmentation")
        axes[2].set_ylabel("Test accuracy")
        axes[2].set_title("(c) Data augmentation")
        axes[2].grid(True, axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["b_ablation"])
    plt.close()


def _plot_cost_tradeoff(df_test: pd.DataFrame) -> None:
    """Scatter accuracy against runtime for both tasks."""
    df = df_test.copy()
    df = df.dropna(subset=["run_time_sec", "accuracy"])
    if df.empty:
        return
    plt.figure(figsize=(6, 4))
    for task, marker in [("A", "o"), ("B", "s")]:
        sub = df[df["task"] == task]
        if sub.empty:
            continue
        plt.scatter(sub["run_time_sec"], sub["accuracy"], label=f"Task {task}", marker=marker)
    plt.xlabel("Wall-clock time (sec)")
    plt.ylabel("Test accuracy")
    plt.title("Accuracy vs computational cost")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["cost_tradeoff"])
    plt.close()


def _write_best_table(df_test: pd.DataFrame, out_path: Path) -> None:
    """Write LaTeX table for best-performing model per task."""
    best = (
        df_test.sort_values(["task", "accuracy"], ascending=[True, False])
        .groupby("task")
        .head(1)
        .copy()
    )
    if best.empty:
        return

    lines = []
    lines.append("\\begin{tabularx}{0.48\\textwidth}{lcccc}")
    lines.append("\\toprule")
    lines.append("Model (test) & Acc & Prec & Rec & F1 \\\\")
    lines.append("\\midrule")
    for _, row in best.iterrows():
        model_name = "SVM" if row["task"] == "A" else str(row.get("model", "CNN"))
        row_str = (
            f"{model_name} & {row['accuracy']:.2f} & {row['precision']:.2f} "
            f"& {row['recall']:.2f} & {row['f1']:.2f} \\\\"
        )
        lines.append(row_str)
    lines.append("\\bottomrule")
    lines.append("\\end{tabularx}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_radar(df_test: pd.DataFrame) -> None:
    """Plot radar chart comparing best Task A vs Task B metrics."""
    best = (
        df_test.sort_values(["task", "accuracy"], ascending=[True, False])
        .groupby("task")
        .head(1)
        .copy()
    )
    if best.empty or len(best["task"].unique()) < 2:
        return
    metrics = ["accuracy", "precision", "recall", "f1"]
    best["efficiency"] = 1.0 / best["run_time_sec"].replace(0, np.nan)
    metrics.append("efficiency")
    rows = []
    for _, row in best.iterrows():
        vals = [row[m] for m in metrics]
        rows.append((row["task"], vals))
    data = np.array([r[1] for r in rows], dtype=float)
    # normalise per metric
    max_vals = np.max(data, axis=0, keepdims=True)
    data_norm = data / max_vals
    labels = metrics
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)
    for (task, vals), norm in zip(rows, data_norm):
        vals_cycle = norm.tolist()
        vals_cycle += vals_cycle[:1]
        ax.plot(angles, vals_cycle, label=f"Task {task}", linewidth=2)
        ax.fill(angles, vals_cycle, alpha=0.15)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels([])
    ax.set_title("Multi-metric radar (normed to best per metric)")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1))
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["radar"])
    plt.close()


def _plot_heatmap(df_test: pd.DataFrame) -> None:
    """Plot accuracy heatmap for PCA dims vs C (Task A)."""
    sub = df_test[(df_test["task"] == "A") & (df_test["study"] == "A_heatmap")].copy()
    if sub.empty:
        return
    pivot = sub.pivot_table(index="pca_n", columns="C", values="accuracy")
    plt.figure(figsize=(6, 4))
    sns = __import__("seaborn")
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis")
    plt.title("Task A accuracy heatmap (PCA dims vs C)")
    plt.ylabel("PCA components")
    plt.xlabel("SVM C")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["heatmap"])
    plt.close()


def _plot_roc(a_run: Dict[str, Any], b_run: Dict[str, Any]) -> None:
    """Plot ROC curves for SVM and CNN runs."""
    labels_a, probs_a = _svm_scores(a_run)
    labels_b, probs_b = _cnn_scores(b_run)
    plt.figure(figsize=(6, 5))
    if labels_a is not None:
        fpr, tpr, _ = roc_curve(labels_a, probs_a)
        auc_a = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"SVM (AUC={auc_a:.2f})")
    if labels_b is not None:
        fpr, tpr, _ = roc_curve(labels_b, probs_b)
        auc_b = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"CNN (AUC={auc_b:.2f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves (Task A vs Task B)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["roc"])
    plt.close()


def _plot_pr_curve(a_run: Dict[str, Any], b_run: Dict[str, Any]) -> None:
    """Plot precision-recall curves for SVM and CNN runs."""
    def pr_from_probs(labels, probs, label):
        """Build PR arrays and average precision for a model."""
        if labels is None:
            return None
        precision, recall, _ = precision_recall_curve(labels, probs)
        ap = average_precision_score(labels, probs)
        return precision, recall, ap, label

    labels_a, probs_a = _svm_scores(a_run)
    labels_b, probs_b = _cnn_scores(b_run)

    plt.figure(figsize=(6, 5))
    curves = []
    if labels_a is not None:
        pa = pr_from_probs(labels_a, probs_a, "SVM")
        if pa:
            curves.append(pa)
    if labels_b is not None:
        pb = pr_from_probs(labels_b, probs_b, "CNN")
        if pb:
            curves.append(pb)
    for precision, recall, ap, label in curves:
        plt.plot(recall, precision, label=f"{label} (AP={ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves (Task A vs Task B)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["pr_curve"])
    plt.close()


def _svm_scores(run: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Load SVM pipeline and return labels/probabilities on test split."""
    model_path = Path(run["run_dir"]) / "svm_pipeline.joblib"
    if not model_path.exists():
        return None, None
    clf = joblib.load(model_path)
    ds_root = Path(run["metrics"]["dataset_root"])
    ds = BreastMNIST(split="test", download=True, root=ds_root, transform=None)
    imgs = ds.imgs.astype(np.float32) / 255.0
    labels = ds.labels.squeeze()
    probs = clf.predict_proba(imgs)[:, 1]
    return labels, probs


def _cnn_scores(run: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Load CNN checkpoint and return labels/probabilities on test split."""
    cfg = run["config"]
    ds_root = Path(run["metrics"]["dataset_root"])
    # build loaders without augmentation
    _, _, test_loader = get_dataloaders(
        dataset_root=ds_root,
        batch_size=int(cfg.get("data", {}).get("batch_size", 32)),
        num_workers=int(cfg.get("data", {}).get("num_workers", 0)),
        subset_ratio=float(cfg.get("data", {}).get("subset_ratio", 1.0)),
        aug_cfg={"enabled": False},
        seed=int(cfg.get("random_seed", 42)),
    )
    model = build_b_model(cfg["model"]["name"], cfg["model"].get("params", {}))
    ckpt = Path(run["run_dir"]) / "best_model.pt"
    if not ckpt.exists():
        return None, None
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_probs.append(probs.numpy())
            all_labels.append(labels.squeeze().numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def _plot_feature_pipeline(df_test: pd.DataFrame) -> None:
    """Compare Task A feature pipelines on accuracy/F1/runtime."""
    sub = df_test[(df_test["task"] == "A") & (df_test["study"] == "A_features")].copy()
    if sub.empty:
        return
    # Aggregate accuracy and f1 plus runtime
    sub["feature_method"] = sub["feature_method"].fillna("flatten")
    metrics = (
        sub.groupby("feature_method")
        .agg({"accuracy": "mean", "f1": "mean", "run_time_sec": "mean"})
        .reset_index()
    )
    _fig, ax1 = plt.subplots(figsize=(6, 4))
    width = 0.35
    x = np.arange(len(metrics))
    ax1.bar(x - width / 2, metrics["accuracy"], width=width, label="Accuracy")
    ax1.bar(x + width / 2, metrics["f1"], width=width, label="F1")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics["feature_method"])
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(x, metrics["run_time_sec"], color="black", marker="o", label="Runtime (s)")
    ax2.set_ylabel("Runtime (s)")
    ax2.legend(loc="upper right")

    plt.title("Task A: feature pipeline comparison")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["feature_pipeline"])
    plt.close()


def _plot_b_subset(df_test: pd.DataFrame) -> None:
    """Plot Task B performance as subset_ratio varies."""
    sub = df_test[(df_test["task"] == "B") & (df_test["study"] == "B_subset")].copy()
    if sub.empty:
        return
    sub = sub.sort_values("subset_ratio")
    plt.figure(figsize=(6, 4))
    plt.plot(sub["subset_ratio"], sub["accuracy"], marker="o", label="Accuracy")
    plt.plot(sub["subset_ratio"], sub["f1"], marker="s", label="F1")
    plt.xlabel("subset_ratio")
    plt.ylabel("Score")
    plt.title("Task B: data budget (subset_ratio) vs performance")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / FIG["b_subset"])
    plt.close()


def main():
    """Entry point to generate experiments, figures, and tables."""
    # pylint: disable=too-many-locals,too-many-statements
    ensure_dirs()
    dataset_overview()

    base_a = load_yaml(BASE_CONFIG_A)
    base_b = load_yaml(BASE_CONFIG_B)

    records: List[Dict[str, Any]] = []

    # -----------------------------
    # Baseline single runs (for curves + confusion matrices)
    # -----------------------------
    a_base = run_task_a(
        base_a,
        {
            "experiment_name": "A_base",
            "data": {"subset_ratio": 1.0, "augmentation": {"enabled": False}},
            "features": {"method": "pca", "params": {"pca_n_components": 50}},
            "model": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        },
        study="A_baseline",
    )
    records.extend(collect_record(a_base))
    _copy_if_exists(a_base["run_dir"] / "learning_curve.png", IMAGES_DIR / FIG["a_learning_curve"])
    _copy_if_exists(
        a_base["run_dir"] / "test_confusion_matrix.png", IMAGES_DIR / FIG["a_cm_test"]
    )
    _copy_if_exists(
        a_base["run_dir"] / "test_confusion_matrix_norm.png",
        IMAGES_DIR / FIG["a_cm_test_norm"],
    )

    b_base = run_task_b(
        base_b,
        {
            "experiment_name": "B_base",
            "data": {"subset_ratio": 1.0, "augmentation": {"enabled": True}},
            "model": {"name": "SimpleCNN", "params": {"hidden_units": [32, 64, 128]}},
            "training": {"epochs": 50, "early_stopping": {"enabled": True, "patience": 10}},
        },
        study="B_baseline",
    )
    records.extend(collect_record(b_base))
    _copy_if_exists(b_base["run_dir"] / "loss_curve.png", IMAGES_DIR / FIG["b_loss_curve"])
    _copy_if_exists(
        b_base["run_dir"] / "accuracy_curve.png", IMAGES_DIR / FIG["b_acc_curve"]
    )
    _copy_if_exists(
        b_base["run_dir"] / "test_confusion_matrix.png", IMAGES_DIR / FIG["b_cm_test"]
    )
    _copy_if_exists(
        b_base["run_dir"] / "test_confusion_matrix_norm.png",
        IMAGES_DIR / FIG["b_cm_test_norm"],
    )

    # -----------------------------
    # Task A sweeps
    # -----------------------------
    for c_value in [0.1, 1.0, 10.0]:
        run = run_task_a(
            base_a,
            {
                "experiment_name": f"A_cap_C{c_value}",
                "data": {"subset_ratio": 1.0, "augmentation": {"enabled": False}},
                "features": {"method": "pca", "params": {"pca_n_components": 50}},
                "model": {"kernel": "rbf", "C": c_value, "gamma": "scale"},
            },
            study="A_capacity",
        )
        records.extend(collect_record(run))

    for subset in [0.25, 0.5, 1.0]:
        run = run_task_a(
            base_a,
            {
                "experiment_name": f"A_budget_sub{subset}",
                "data": {"subset_ratio": subset, "augmentation": {"enabled": False}},
                "features": {"method": "pca", "params": {"pca_n_components": 50}},
                "model": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
            },
            study="A_budget",
        )
        records.extend(collect_record(run))

    for aug_flag in [False, True]:
        run = run_task_a(
            base_a,
            {
                "experiment_name": f"A_aug_{'on' if aug_flag else 'off'}",
                "data": {"subset_ratio": 1.0, "augmentation": {"enabled": aug_flag, "factor": 2}},
                "features": {"method": "pca", "params": {"pca_n_components": 50}},
                "model": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
            },
            study="A_augmentation",
        )
        records.extend(collect_record(run))

    # Heatmap sweep (PCA dims x C) for visualising hyper-parameter landscape
    for pca_n in [16, 32, 64]:
        for c_value in [0.1, 1.0, 10.0]:
            run = run_task_a(
                base_a,
                {
                    "experiment_name": f"A_heatmap_p{pca_n}_C{c_value}",
                    "data": {"subset_ratio": 1.0, "augmentation": {"enabled": False}},
                    "features": {"method": "pca", "params": {"pca_n_components": pca_n}},
                    "model": {"kernel": "rbf", "C": c_value, "gamma": "scale"},
                },
                study="A_heatmap",
            )
            records.extend(collect_record(run))

    # -----------------------------
    # Task A feature pipeline study (raw vs PCA vs HOG)
    # -----------------------------
    feature_settings = [
        ("flatten", {"method": "flatten", "params": {}}),
        ("pca50", {"method": "pca", "params": {"pca_n_components": 50}}),
        (
            "hog",
            {
                "method": "hog",
                "params": {
                    "hog_orientations": 9,
                    "hog_pixels_per_cell": [8, 8],
                    "hog_cells_per_block": [2, 2],
                },
            },
        ),
    ]
    for tag, feat_cfg in feature_settings:
        run = run_task_a(
            base_a,
            {
                "experiment_name": f"A_feat_{tag}",
                "data": {"subset_ratio": 1.0, "augmentation": {"enabled": False}},
                "features": feat_cfg,
                "model": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
            },
            study="A_features",
        )
        records.extend(collect_record(run))

    # -----------------------------
    # Task B sweeps
    # -----------------------------
    capacity_models = [
        ("LeNet", {"input_channels": 1, "num_classes": 2}),
        (
            "SimpleCNN",
            {"input_channels": 1, "num_classes": 2, "hidden_units": [16, 32, 64]},
        ),
        (
            "SimpleCNN",
            {"input_channels": 1, "num_classes": 2, "hidden_units": [32, 64, 128]},
        ),
        (
            "SimpleCNN",
            {"input_channels": 1, "num_classes": 2, "hidden_units": [64, 128, 256]},
        ),
    ]
    for name, params in capacity_models:
        tag = (
            name
            if name != "SimpleCNN"
            else "SimpleCNN_" + "-".join(map(str, params["hidden_units"]))
        )
        run = run_task_b(
            base_b,
            {
                "experiment_name": f"B_cap_{tag}",
                "data": {"subset_ratio": 1.0, "augmentation": {"enabled": True}},
                "model": {"name": name, "params": params},
                "training": {"epochs": 50, "early_stopping": {"enabled": True, "patience": 10}},
            },
            study="B_capacity",
        )
        records.extend(collect_record(run))

    for epochs in [10, 30, 50]:
        run = run_task_b(
            base_b,
            {
                "experiment_name": f"B_budget_e{epochs}",
                "data": {"subset_ratio": 1.0, "augmentation": {"enabled": True}},
                "model": {"name": "SimpleCNN", "params": {"hidden_units": [32, 64, 128]}},
                "training": {"epochs": epochs, "early_stopping": {"enabled": False}},
            },
            study="B_budget",
        )
        records.extend(collect_record(run))

    for aug_flag in [False, True]:
        run = run_task_b(
            base_b,
            {
                "experiment_name": f"B_aug_{'on' if aug_flag else 'off'}",
                "data": {"subset_ratio": 1.0, "augmentation": {"enabled": aug_flag}},
                "model": {"name": "SimpleCNN", "params": {"hidden_units": [32, 64, 128]}},
                "training": {"epochs": 50, "early_stopping": {"enabled": True, "patience": 10}},
            },
            study="B_augmentation",
        )
        records.extend(collect_record(run))

    for subset in [0.25, 0.5, 1.0]:
        run = run_task_b(
            base_b,
            {
                "experiment_name": f"B_subset_sub{subset}",
                "data": {"subset_ratio": subset, "augmentation": {"enabled": True}},
                "model": {"name": "SimpleCNN", "params": {"hidden_units": [32, 64, 128]}},
                "training": {"epochs": 50, "early_stopping": {"enabled": True, "patience": 10}},
            },
            study="B_subset",
        )
        records.extend(collect_record(run))

    df = pd.DataFrame(records)
    csv_path = TABLES_DIR / "experiments_summary.csv"
    df.to_csv(csv_path, index=False)

    df_test = df[df["split"] == "test"].copy()
    _plot_task_a_ablation(df_test)
    _plot_task_b_ablation(df_test)
    _plot_cost_tradeoff(df_test)
    _write_best_table(df_test, TABLES_DIR / "tab_best_results.tex")
    _plot_radar(df_test)
    _plot_heatmap(df_test)
    _plot_roc(a_base, b_base)
    _plot_pr_curve(a_base, b_base)
    _plot_feature_pipeline(df_test)
    _plot_b_subset(df_test)


if __name__ == "__main__":
    main()
