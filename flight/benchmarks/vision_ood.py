"""Benchmarks 1 & 2: Natural Vision (CIFAR-10 Label Efficiency) & OOD Corruptions (CIFAR-10-C).

Uses official torchvision CIFAR-10 (`real_gt`) and generates all 15 deterministic
Hendrycks & Dietterich (ICLR 2019) common corruption families across 5 severity levels
directly on float [0, 1] test images before standard normalization.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Tuple
import zlib

import numpy as np
from PIL import Image
import scipy.ndimage
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision
import torchvision.transforms as T


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def _normalize_batch(imgs_01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR10_MEAN, dtype=imgs_01.dtype, device=imgs_01.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, dtype=imgs_01.dtype, device=imgs_01.device).view(1, 3, 1, 1)
    return (imgs_01 - mean) / std


# --- 15 Hendrycks & Dietterich Common Corruptions (Severities 1..5) ---

def _c_gaussian_noise(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    c = [0.04, 0.08, 0.12, 0.16, 0.22][sev - 1]
    return np.clip(x + rng.normal(0, c, size=x.shape), 0.0, 1.0)


def _c_shot_noise(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    c = [120.0, 60.0, 35.0, 18.0, 10.0][sev - 1]
    return np.clip(rng.poisson(np.maximum(x * c, 0.0)) / c, 0.0, 1.0)


def _c_impulse_noise(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    c = [0.015, 0.03, 0.06, 0.10, 0.15][sev - 1]
    out = x.copy()
    u = rng.random(x.shape)
    out[u < (c / 2.0)] = 0.0
    out[u > 1.0 - (c / 2.0)] = 1.0
    return out


def _c_defocus_blur(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    sigma = [0.4, 0.7, 1.1, 1.5, 2.0][sev - 1]
    return np.clip(scipy.ndimage.gaussian_filter(x, sigma=(0, 0, sigma, sigma)), 0.0, 1.0)


def _c_glass_blur(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    sigma, delta = [(0.3, 1), (0.5, 1), (0.7, 2), (0.9, 2), (1.2, 3)][sev - 1]
    out = scipy.ndimage.gaussian_filter(x, sigma=(0, 0, sigma, sigma))
    h, w = out.shape[2], out.shape[3]
    dy = rng.integers(-delta, delta + 1, size=(h, w))
    dx = rng.integers(-delta, delta + 1, size=(h, w))
    yy = np.clip(np.arange(h)[:, None] + dy, 0, h - 1)
    xx = np.clip(np.arange(w)[None, :] + dx, 0, w - 1)
    out = out[:, :, yy, xx]
    return np.clip(scipy.ndimage.gaussian_filter(out, sigma=(0, 0, sigma * 0.5, sigma * 0.5)), 0.0, 1.0)


def _c_motion_blur(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    klen = [3, 5, 7, 9, 11][sev - 1]
    kernel = np.zeros((klen, klen), dtype=np.float32)
    kernel[klen // 2, :] = 1.0 / klen
    return np.clip(scipy.ndimage.convolve(x, kernel[None, None, :, :], mode="reflect"), 0.0, 1.0)


def _c_zoom_blur(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    max_z = [1.06, 1.12, 1.18, 1.25, 1.33][sev - 1]
    factors = np.linspace(1.0, max_z, 3)
    h, w = x.shape[2], x.shape[3]
    acc = np.zeros_like(x)
    t_x = torch.from_numpy(x.astype(np.float32))
    for z in factors:
        nh, nw = int(round(h * z)), int(round(w * z))
        up = torch.nn.functional.interpolate(t_x, size=(nh, nw), mode="bilinear", align_corners=False)
        top = (nh - h) // 2
        left = (nw - w) // 2
        acc += up[:, :, top : top + h, left : left + w].numpy()
    return np.clip(acc / len(factors), 0.0, 1.0)


def _c_snow(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    dens, bright = [(0.04, 0.15), (0.08, 0.22), (0.13, 0.30), (0.18, 0.38), (0.25, 0.46)][sev - 1]
    flakes = (rng.random((x.shape[0], 1, x.shape[2], x.shape[3])) < dens).astype(np.float32)
    flakes = scipy.ndimage.gaussian_filter(flakes, sigma=(0, 0, 0.8, 0.8))
    flakes = np.clip(flakes * 2.2, 0.0, 1.0)
    gray = x.mean(axis=1, keepdims=True)
    tinted = np.maximum(x, gray * 0.7 + bright)
    return np.clip(tinted + 0.65 * flakes, 0.0, 1.0)


def _c_frost(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    alpha, offset = [(0.88, 0.12), (0.78, 0.20), (0.68, 0.28), (0.58, 0.36), (0.48, 0.45)][sev - 1]
    veil = scipy.ndimage.gaussian_filter(
        rng.uniform(0.5, 1.0, size=(x.shape[0], 1, x.shape[2], x.shape[3])).astype(np.float32),
        sigma=(0, 0, 2.5, 2.5),
    )
    frost_tint = veil * np.array([0.85, 0.93, 1.0], dtype=np.float32).reshape(1, 3, 1, 1)
    return np.clip(alpha * x + offset * frost_tint, 0.0, 1.0)


def _c_fog(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    c = [0.22, 0.36, 0.50, 0.64, 0.76][sev - 1]
    haze = scipy.ndimage.gaussian_filter(
        rng.uniform(0.65, 1.0, size=(x.shape[0], 1, x.shape[2], x.shape[3])).astype(np.float32),
        sigma=(0, 0, 4.0, 4.0),
    )
    return np.clip((1.0 - c) * x + c * haze, 0.0, 1.0)


def _c_brightness(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    c = [0.10, 0.20, 0.30, 0.40, 0.50][sev - 1]
    return np.clip(x + c, 0.0, 1.0)


def _c_contrast(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    c = [0.65, 0.48, 0.34, 0.22, 0.13][sev - 1]
    means = x.mean(axis=(2, 3), keepdims=True)
    return np.clip((x - means) * c + means, 0.0, 1.0)


def _c_elastic_transform(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    amp = [0.8, 1.4, 2.0, 2.7, 3.5][sev - 1]
    h, w = x.shape[2], x.shape[3]
    dy = scipy.ndimage.gaussian_filter(rng.uniform(-1, 1, size=(h, w)), sigma=3.0) * amp
    dx = scipy.ndimage.gaussian_filter(rng.uniform(-1, 1, size=(h, w)), sigma=3.0) * amp
    yy = np.clip(np.round(np.arange(h)[:, None] + dy).astype(int), 0, h - 1)
    xx = np.clip(np.round(np.arange(w)[None, :] + dx).astype(int), 0, w - 1)
    return x[:, :, yy, xx]


def _c_pixelate(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    sz = [24, 20, 16, 12, 8][sev - 1]
    h, w = x.shape[2], x.shape[3]
    t_x = torch.from_numpy(x.astype(np.float32))
    down = torch.nn.functional.interpolate(t_x, size=(sz, sz), mode="area")
    up = torch.nn.functional.interpolate(down, size=(h, w), mode="nearest")
    return np.clip(up.numpy(), 0.0, 1.0)


def _c_jpeg_compression(x: np.ndarray, sev: int, rng: np.random.Generator) -> np.ndarray:
    qual = [55, 40, 28, 18, 10][sev - 1]
    out = np.empty_like(x)
    uint_imgs = np.clip(np.round(x.transpose(0, 2, 3, 1) * 255.0), 0, 255).astype(np.uint8)
    for i in range(len(uint_imgs)):
        buf = BytesIO()
        Image.fromarray(uint_imgs[i]).save(buf, format="JPEG", quality=qual)
        buf.seek(0)
        dec = np.asarray(Image.open(buf), dtype=np.float32) / 255.0
        out[i] = dec.transpose(2, 0, 1)
    return out


CORRUPTION_REGISTRY: Dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "gaussian_noise": _c_gaussian_noise,
    "shot_noise": _c_shot_noise,
    "impulse_noise": _c_impulse_noise,
    "defocus_blur": _c_defocus_blur,
    "glass_blur": _c_glass_blur,
    "motion_blur": _c_motion_blur,
    "zoom_blur": _c_zoom_blur,
    "snow": _c_snow,
    "frost": _c_frost,
    "fog": _c_fog,
    "brightness": _c_brightness,
    "contrast": _c_contrast,
    "elastic_transform": _c_elastic_transform,
    "pixelate": _c_pixelate,
    "jpeg_compression": _c_jpeg_compression,
}


def load_cifar10_splits(
    data_root: Path,
    train_subset_size: int = 12000,
    val_size: int = 2000,
    test_size: int = 2000,
    label_fraction: float = 1.0,
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, np.ndarray, np.ndarray]:
    """Load stratified official CIFAR-10 splits and raw [0,1] test array for CIFAR-10-C evaluation."""
    data_root.mkdir(parents=True, exist_ok=True)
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

    full_train_aug = torchvision.datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=train_tf)
    full_train_clean = torchvision.datasets.CIFAR10(root=str(data_root), train=True, download=False, transform=eval_tf)
    full_test = torchvision.datasets.CIFAR10(root=str(data_root), train=False, download=True, transform=eval_tf)

    rng = np.random.default_rng(seed)
    targets = np.asarray(full_train_aug.targets)
    train_indices = []
    val_indices = []
    per_class_train = max(10, int(round((train_subset_size * label_fraction) / 10)))
    per_class_val = val_size // 10

    for cls in range(10):
        cls_idx = np.where(targets == cls)[0]
        rng.shuffle(cls_idx)
        val_indices.extend(cls_idx[:per_class_val].tolist())
        train_indices.extend(cls_idx[per_class_val : per_class_val + per_class_train].tolist())

    test_targets = np.asarray(full_test.targets)
    test_indices = []
    per_class_test = test_size // 10
    rng_test = np.random.default_rng(2027)  # Fixed held-out test set across all seeds/methods!
    for cls in range(10):
        cls_idx = np.where(test_targets == cls)[0]
        rng_test.shuffle(cls_idx)
        test_indices.extend(cls_idx[:per_class_test].tolist())

    raw_test_01 = (full_test.data[test_indices].astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    raw_test_labels = test_targets[test_indices].astype(np.int64)

    train_loader = DataLoader(Subset(full_train_aug, train_indices), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(full_train_clean, val_indices), batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(full_test, test_indices), batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, raw_test_01, raw_test_labels


_CORRUPTION_TENSOR_CACHE: Dict[Tuple[int, float, str, int], torch.Tensor] = {}


@torch.no_grad()
def evaluate_cifar10c_suite(
    model: torch.nn.Module,
    raw_test_01: np.ndarray,
    raw_test_labels: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, List[float]]:
    """Evaluate a trained model across all 15 CIFAR-10-C corruptions x 5 severities (75 OOD splits)."""
    model.eval()
    results: Dict[str, List[float]] = {}
    targets_t = torch.from_numpy(raw_test_labels).to(device)
    arr_sig = float(raw_test_01[0, 0, 0, 0]) if raw_test_01.size > 0 else 0.0
    n_samples = int(raw_test_01.shape[0])

    for cname, c_fn in CORRUPTION_REGISTRY.items():
        sev_accs = []
        c_hash = zlib.crc32(cname.encode("utf-8")) % 9973
        for sev in range(1, 6):
            ckey = (n_samples, arr_sig, cname, sev)
            x_cpu = _CORRUPTION_TENSOR_CACHE.get(ckey)
            if x_cpu is None:
                rng = np.random.default_rng(10000 + c_hash + sev * 31)
                corrupted_01 = c_fn(raw_test_01, sev, rng).astype(np.float32)
                x_cpu = _normalize_batch(torch.from_numpy(corrupted_01))
                _CORRUPTION_TENSOR_CACHE[ckey] = x_cpu
            x_norm = x_cpu.to(device)
            preds = []
            for start in range(0, len(x_norm), batch_size):
                logits = model(x_norm[start : start + batch_size])
                preds.append(logits.argmax(dim=-1))
            pred_all = torch.cat(preds, dim=0)
            acc = float((pred_all == targets_t).float().mean().item() * 100.0)
            sev_accs.append(acc)
        results[cname] = sev_accs
    return results
