"""Benchmark 4: Sequential Visual Stream Processing (32-step sCIFAR-10 & 49-step psMNIST).

Implements:
1. `sCIFAR-10`: 32-step row-by-row sequential color stream ([B, 32, 96]) from official CIFAR-10.
2. `psMNIST`: 49-step (16-pixel patch-permuted) fixed-permutation sequential MNIST stream ([B, 49, 16]).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as T

from flight.benchmarks.vision_ood import CIFAR10_MEAN, CIFAR10_STD


class _RowStreamDataset(Dataset):
    """Wraps a [C, H, W] image dataset into a [H, C * W] temporal sequence dataset."""

    def __init__(self, base_ds: Dataset) -> None:
        self.base_ds = base_ds

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.base_ds[idx]  # [C, H, W]
        c, h, w = img.shape
        seq = img.permute(1, 0, 2).reshape(h, c * w)  # [T=H, D=C*W]
        return seq, int(label)


def load_scifar10_stream(
    data_root: Path,
    train_size: int = 10000,
    val_size: int = 2000,
    test_size: int = 2000,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Load 32-step sequential row-by-row CIFAR-10 (`real_gt`, seq_input_dim=96)."""
    tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    full_train = torchvision.datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=tf)
    full_test = torchvision.datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=tf)

    rng = np.random.default_rng(seed)
    targets = np.asarray(full_train.targets)
    tr_idx, va_idx = [], []
    for c in range(10):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        va_idx.extend(idx[: val_size // 10].tolist())
        tr_idx.extend(idx[val_size // 10 : val_size // 10 + train_size // 10].tolist())

    rng_t = np.random.default_rng(2027)
    t_targets = np.asarray(full_test.targets)
    te_idx = []
    for c in range(10):
        idx = np.where(t_targets == c)[0]
        rng_t.shuffle(idx)
        te_idx.extend(idx[: test_size // 10].tolist())

    tr_ds = _RowStreamDataset(Subset(full_train, tr_idx))
    va_ds = _RowStreamDataset(Subset(full_train, va_idx))
    te_ds = _RowStreamDataset(Subset(full_test, te_idx))

    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        96,
    )


def load_psmnist_stream(
    data_root: Path,
    train_size: int = 10000,
    val_size: int = 2000,
    test_size: int = 2000,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Load fixed-permutation sequential MNIST (`real_gt`, T=49, seq_input_dim=16)."""
    full_train = torchvision.datasets.MNIST(root=str(data_root), train=True, download=True)
    full_test = torchvision.datasets.MNIST(root=str(data_root), train=False, download=True)

    perm_rng = np.random.default_rng(783)  # Fixed random permutation across all models & seeds
    perm = torch.from_numpy(perm_rng.permutation(784)).long()

    rng = np.random.default_rng(seed)
    targets = full_train.targets.numpy()
    tr_idx, va_idx = [], []
    for c in range(10):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        va_idx.extend(idx[: val_size // 10].tolist())
        tr_idx.extend(idx[val_size // 10 : val_size // 10 + train_size // 10].tolist())

    rng_t = np.random.default_rng(2027)
    t_targets = full_test.targets.numpy()
    te_idx = []
    for c in range(10):
        idx = np.where(t_targets == c)[0]
        rng_t.shuffle(idx)
        te_idx.extend(idx[: test_size // 10].tolist())

    def _to_seq_ds(raw_data: torch.Tensor, raw_y: torch.Tensor, indices: list[int]) -> torch.utils.data.TensorDataset:
        idx_t = torch.tensor(indices, dtype=torch.long)
        x = ((raw_data[idx_t].float() / 255.0) - 0.1307) / 0.3081
        x = x.view(-1, 784)[:, perm].view(-1, 49, 16).contiguous()
        y = raw_y[idx_t].long()
        return torch.utils.data.TensorDataset(x, y)

    tr_ds = _to_seq_ds(full_train.data, full_train.targets, tr_idx)
    va_ds = _to_seq_ds(full_train.data, full_train.targets, va_idx)
    te_ds = _to_seq_ds(full_test.data, full_test.targets, te_idx)

    return (
        DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        16,
    )
