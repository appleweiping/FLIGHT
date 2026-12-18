"""Benchmark 6: Replay-Free Class-Incremental Continual Learning (5-Task Split-CIFAR-10).

Partitions CIFAR-10 into 5 sequential disjoint 2-class tasks:
  T1: {0, 1}, T2: {2, 3}, T3: {4, 5}, T4: {6, 7}, T5: {8, 9}
with ZERO exemplar replay buffer (`replay_buffer_size = 0`).
Tests whether FLIGHT's Mushroom Body APL sparse k-WTA Kenyon-Cell expansion +
Dopaminergic Three-Factor Synaptic Consolidation (`DTEP`) mitigates catastrophic
forgetting compared to standard and 2026 connectome baselines.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T

from flight.benchmarks.vision_ood import CIFAR10_MEAN, CIFAR10_STD


TASK_CLASS_PAIRS: List[Tuple[int, int]] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
]


def load_split_cifar10_tasks(
    data_root: Path,
    samples_per_class_train: int = 800,
    samples_per_class_test: int = 200,
    batch_size: int = 64,
    seed: int = 42,
) -> Tuple[List[DataLoader], List[DataLoader]]:
    """Create 5 sequential train loaders and 5 task-specific test loaders over shared 10-way label space."""
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    eval_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    full_train = torchvision.datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=train_tf)
    full_test = torchvision.datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=eval_tf)

    rng = np.random.default_rng(seed)
    rng_test = np.random.default_rng(2027)
    tr_targets = np.asarray(full_train.targets)
    te_targets = np.asarray(full_test.targets)

    train_loaders: List[DataLoader] = []
    test_loaders: List[DataLoader] = []

    for c1, c2 in TASK_CLASS_PAIRS:
        tr_idx = []
        te_idx = []
        for c in (c1, c2):
            c_tr = np.where(tr_targets == c)[0]
            rng.shuffle(c_tr)
            tr_idx.extend(c_tr[:samples_per_class_train].tolist())

            c_te = np.where(te_targets == c)[0]
            rng_test.shuffle(c_te)
            te_idx.extend(c_te[:samples_per_class_test].tolist())

        train_loaders.append(DataLoader(Subset(full_train, tr_idx), batch_size=batch_size, shuffle=True, num_workers=0))
        test_loaders.append(DataLoader(Subset(full_test, te_idx), batch_size=batch_size, shuffle=False, num_workers=0))

    return train_loaders, test_loaders
