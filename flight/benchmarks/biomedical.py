"""Benchmark 3: Cross-Domain Biomedical Visual Generalization (MedMNIST v2).

Evaluates clinical generalization on real patient imaging datasets (`real_gt`):
  - `PathMNIST`: 9-class colorectal cancer histopathology (NCT-CRC-HE-100K, 3x28x28 RGB)
  - `PneumoniaMNIST`: Binary pediatric chest X-ray pneumonia classification (1->3ch 28x28)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T


def load_medmnist_benchmark(
    dataset_flag: str,
    data_root: Path,
    max_train_samples: int = 9000,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Load official MedMNIST v2 train/val/test splits upsampled to 3x32x32 RGB."""
    import medmnist
    from medmnist import INFO

    data_root.mkdir(parents=True, exist_ok=True)
    info = INFO[dataset_flag]
    data_cls = getattr(medmnist, info["python_class"])
    num_classes = len(info["label"])
    n_channels = int(info["n_channels"])

    def _to_3ch(t: torch.Tensor) -> torch.Tensor:
        return t.expand(3, -1, -1) if t.shape[0] == 1 else t

    train_tf = T.Compose([
        T.Resize((32, 32)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Lambda(_to_3ch),
        T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
    ])
    eval_tf = T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Lambda(_to_3ch),
        T.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
    ])

    train_ds = data_cls(split="train", transform=train_tf, download=True, root=str(data_root))
    val_ds = data_cls(split="val", transform=eval_tf, download=True, root=str(data_root))
    test_ds = data_cls(split="test", transform=eval_tf, download=True, root=str(data_root))

    if len(train_ds) > max_train_samples:
        rng = np.random.default_rng(seed)
        labels = train_ds.labels.squeeze()
        chosen = []
        per_cls = max(20, max_train_samples // num_classes)
        for c in range(num_classes):
            idx = np.where(labels == c)[0]
            rng.shuffle(idx)
            chosen.extend(idx[:per_cls].tolist())
        train_ds = Subset(train_ds, chosen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader, num_classes
