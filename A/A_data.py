"""Data loading and augmentation utilities for Task A (SVM)."""
# pylint: disable=invalid-name,duplicate-code

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from medmnist import BreastMNIST
import torch
from torchvision import transforms


def _build_augmentations(aug_cfg: Dict) -> transforms.Compose:
    """Create a torchvision augmentation pipeline from config."""
    pre_ops = []
    post_ops = []
    types = aug_cfg.get("types", [])
    for aug in types:
        name = aug.get("name")
        if name == "RandomHorizontalFlip":
            pre_ops.append(transforms.RandomHorizontalFlip(p=aug.get("p", 0.5)))
        elif name == "RandomRotation":
            pre_ops.append(transforms.RandomRotation(degrees=aug.get("degrees", 15)))
        elif name == "GaussianNoise":
            std = aug.get("std", 0.05)
            post_ops.append(transforms.Lambda(lambda x, s=std: x + torch.randn_like(x) * s))
    pre_ops.append(transforms.ToTensor())
    pipeline = pre_ops + post_ops
    return transforms.Compose(pipeline)


def _apply_augmentations(
    images: np.ndarray,
    labels: np.ndarray,
    aug_cfg: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply offline augmentations and concatenate to the dataset."""
    if not aug_cfg.get("enabled", False):
        return images, labels

    factor = int(aug_cfg.get("factor", 1))
    if factor <= 1:
        return images, labels

    transform = _build_augmentations(aug_cfg)
    aug_images = []
    aug_labels = []
    for _ in range(factor - 1):
        for img, label in zip(images, labels):
            if img.ndim == 2:
                pil_img = Image.fromarray(img.astype(np.uint8), mode="L")
            elif img.ndim == 3 and img.shape[-1] == 3:
                pil_img = Image.fromarray(img.astype(np.uint8), mode="RGB")
            else:
                pil_img = Image.fromarray(img.squeeze().astype(np.uint8), mode="L")
            tensor_img = transform(pil_img)
            arr = (tensor_img.squeeze().numpy() * 255).astype(np.uint8)
            aug_images.append(arr)
            aug_labels.append(label)

    if not aug_images:
        return images, labels

    all_images = np.concatenate([images, np.stack(aug_images)], axis=0)
    all_labels = np.concatenate([labels, np.array(aug_labels)], axis=0)
    return all_images, all_labels


def _resolve_dataset_root(dataset_root: Path) -> Path:
    """
    Allow flexible dataset placement:
    - Use provided path if exists.
    - Try <path>/BreastMNIST.
    - Try sibling/parent Datasets and Datasets/BreastMNIST.
    If none exist, fall back to provided path (will be created/downloaded).
    """
    candidates = [
        dataset_root,
        dataset_root / "BreastMNIST",
        dataset_root.parent / "Datasets",
        dataset_root.parent / "Datasets" / "BreastMNIST",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return dataset_root


def load_breastmnist_numpy(
    dataset_root: Path, subset_ratio: float, seed: int, aug_cfg: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load BreastMNIST splits into numpy arrays with optional subsampling/augmentation."""
    # pylint: disable=too-many-locals
    dataset_root = _resolve_dataset_root(Path(dataset_root))
    dataset_root.mkdir(parents=True, exist_ok=True)

    train_ds = BreastMNIST(split="train", download=True, root=dataset_root, transform=None)
    val_ds = BreastMNIST(split="val", download=True, root=dataset_root, transform=None)
    test_ds = BreastMNIST(split="test", download=True, root=dataset_root, transform=None)

    x_train = train_ds.imgs
    y_train = train_ds.labels.squeeze()
    x_val = val_ds.imgs
    y_val = val_ds.labels.squeeze()
    x_test = test_ds.imgs
    y_test = test_ds.labels.squeeze()

    if subset_ratio < 1.0:
        rng = np.random.default_rng(seed)
        total = len(x_train)
        keep = max(1, int(total * subset_ratio))
        idx = rng.choice(total, size=keep, replace=False)
        x_train = x_train[idx]
        y_train = y_train[idx]

    x_train, y_train = _apply_augmentations(x_train, y_train, aug_cfg)

    # Normalize to [0,1] float32 for downstream scalers
    x_train = x_train.astype(np.float32) / 255.0
    x_val = x_val.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    return x_train, y_train, x_val, y_val, x_test, y_test
