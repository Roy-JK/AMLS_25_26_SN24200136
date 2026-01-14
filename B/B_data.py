"""Data loading utilities for Task B (CNN)."""
# pylint: disable=invalid-name,duplicate-code

from pathlib import Path
from typing import Dict, Tuple

from medmnist import BreastMNIST
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms


def _build_transforms(aug_cfg: Dict, is_train: bool) -> transforms.Compose:
    """Create torchvision transforms for train/val/test based on config."""
    ops = []
    if is_train and aug_cfg.get("enabled", False):
        for aug in aug_cfg.get("types", []):
            name = aug.get("name")
            if name == "RandomHorizontalFlip":
                ops.append(transforms.RandomHorizontalFlip(p=aug.get("p", 0.5)))
            elif name == "RandomRotation":
                ops.append(transforms.RandomRotation(degrees=aug.get("degrees", 15)))
            elif name == "ColorJitter":
                ops.append(
                    transforms.ColorJitter(
                        brightness=aug.get("brightness", 0.2),
                        contrast=aug.get("contrast", 0.2),
                    )
                )
            elif name == "GaussianBlur":
                ops.append(
                    transforms.GaussianBlur(
                        kernel_size=aug.get("kernel_size", 3),
                        sigma=tuple(aug.get("sigma", [0.1, 2.0])),
                    )
                )
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


def _apply_subset(dataset, subset_ratio: float, seed: int):
    """Optionally subsample a dataset by ratio with a fixed seed."""
    if subset_ratio >= 1.0:
        return dataset
    total = len(dataset)
    keep = max(1, int(total * subset_ratio))
    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total, generator=g)[:keep].tolist()
    return Subset(dataset, indices)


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


def get_dataloaders(
    dataset_root: Path,
    batch_size: int,
    num_workers: int,
    subset_ratio: float,
    aug_cfg: Dict,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test dataloaders for BreastMNIST with optional subsampling."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    dataset_root = _resolve_dataset_root(Path(dataset_root))
    dataset_root.mkdir(parents=True, exist_ok=True)

    train_ds = BreastMNIST(
        split="train",
        download=True,
        root=dataset_root,
        transform=_build_transforms(aug_cfg, is_train=True),
    )
    val_ds = BreastMNIST(
        split="val",
        download=True,
        root=dataset_root,
        transform=_build_transforms({}, is_train=False),
    )
    test_ds = BreastMNIST(
        split="test",
        download=True,
        root=dataset_root,
        transform=_build_transforms({}, is_train=False),
    )

    train_ds = _apply_subset(train_ds, subset_ratio, seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader
