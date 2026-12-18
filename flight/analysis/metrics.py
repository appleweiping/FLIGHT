"""Honest, auditable evaluation metrics (ARIS Experiment Integrity Compliant).

All metrics operate strictly on dataset-provided ground truth (`real_gt`), report
raw unnormalized metrics side-by-side with any standard reference-anchored ratios,
and compute exact statistical uncertainty (multi-seed SD, 10,000-sample bootstrap
95% CI, and finite-ensemble rank r_hat_20).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch


def compute_classification_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """Compute Top-1 Accuracy (%), Macro-F1 (%), and Macro-AUROC (%) against real_gt labels."""
    preds = logits.argmax(axis=-1)
    acc = float((preds == targets).mean() * 100.0)
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100.0)

    # Softmax probabilities for AUROC
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.maximum(exp_l.sum(axis=-1, keepdims=True), 1e-12)

    try:
        if num_classes == 2:
            auroc = float(roc_auc_score(targets, probs[:, 1]) * 100.0)
        else:
            auroc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro") * 100.0)
    except ValueError:
        auroc = float("nan")

    return {
        "top1_acc": acc,
        "macro_f1": macro_f1,
        "macro_auroc": auroc,
    }


def compute_corruption_summary(
    clean_acc: float,
    per_corruption_accs: Dict[str, List[float]],
    reference_errors_by_corruption: Dict[str, float] | None = None,
) -> Dict[str, object]:
    """Summarize 15-corruption x 5-severity OOD performance.

    Reports BOTH:
      - `mean_corrupt_acc` (%): Raw unweighted average accuracy over all 75 conditions
      - `raw_uce` (%): Raw unnormalized Mean Corruption Error = 100 - mean_corrupt_acc
      - `retention_ratio_pct` (%): 100 * mean_corrupt_acc / clean_acc
      - `normalized_mce` (%): Hendrycks & Dietterich reference-anchored mCE (when reference provided,
        shared identically across ALL evaluated methods — never self-normalized!).
    """
    cat_means: Dict[str, float] = {}
    sev_buckets: List[List[float]] = [[] for _ in range(5)]

    for cname, sev_accs in per_corruption_accs.items():
        cat_means[cname] = float(np.mean(sev_accs))
        for s_idx, val in enumerate(sev_accs[:5]):
            sev_buckets[s_idx].append(float(val))

    mean_corrupt_acc = float(np.mean(list(cat_means.values())))
    raw_uce = 100.0 - mean_corrupt_acc
    retention = float(100.0 * mean_corrupt_acc / max(clean_acc, 1e-6))

    norm_mce = None
    if reference_errors_by_corruption is not None:
        ce_ratios = []
        for cname, c_acc in cat_means.items():
            err = 100.0 - c_acc
            ref_err = max(reference_errors_by_corruption.get(cname, 100.0), 1e-3)
            ce_ratios.append(100.0 * err / ref_err)
        norm_mce = float(np.mean(ce_ratios))

    return {
        "clean_acc": float(clean_acc),
        "mean_corrupt_acc": mean_corrupt_acc,
        "raw_uce": raw_uce,
        "retention_ratio_pct": retention,
        "normalized_mce": norm_mce,
        "per_severity_mean_acc": [float(np.mean(b)) for b in sev_buckets if b],
        "per_corruption_mean_acc": cat_means,
    }


def compute_continual_metrics(acc_matrix: np.ndarray) -> Dict[str, float]:
    """Compute standard Class-Incremental Continual Learning metrics from [T, T] task accuracy matrix.

    acc_matrix[i, j] = accuracy (%) on Task j evaluated immediately after training on Task i (for j <= i).
    """
    num_tasks = acc_matrix.shape[0]
    inc_accs = []
    for i in range(num_tasks):
        inc_accs.append(float(np.mean(acc_matrix[i, : i + 1])))

    aia = float(np.mean(inc_accs))
    final_acc = float(inc_accs[-1])

    if num_tasks > 1:
        bwt_diffs = [acc_matrix[num_tasks - 1, j] - acc_matrix[j, j] for j in range(num_tasks - 1)]
        forgetting_diffs = [
            float(np.max(acc_matrix[: num_tasks - 1, j]) - acc_matrix[num_tasks - 1, j])
            for j in range(num_tasks - 1)
        ]
        bwt = float(np.mean(bwt_diffs))
        forgetting = float(np.mean(forgetting_diffs))
    else:
        bwt = 0.0
        forgetting = 0.0

    return {
        "average_incremental_acc": aia,
        "final_average_acc": final_acc,
        "backward_transfer": bwt,
        "average_forgetting": forgetting,
    }


def compute_finite_ensemble_rank_and_bootstrap(
    anatomical_score: float,
    rewire_scores: Sequence[float],
    n_boot: int = 10000,
    seed: int = 2027,
) -> Dict[str, object]:
    """Compute Cho et al. (2026) Eq. (4) finite-ensemble rank r_hat_K and bootstrap 95% CI."""
    arr = np.asarray(rewire_scores, dtype=np.float64)
    k = len(arr)
    num_geq = int(np.sum(arr >= anatomical_score))
    r_hat = float((1 + num_geq) / (k + 1))

    diffs = anatomical_score - arr
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = rng.choice(diffs, size=k, replace=True)
        boot_means[b] = np.mean(sample)

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "anatomical_score": float(anatomical_score),
        "rewire_mean": float(np.mean(arr)),
        "rewire_std": float(np.std(arr, ddof=1) if k > 1 else 0.0),
        "rewire_min": float(np.min(arr)),
        "rewire_max": float(np.max(arr)),
        "mean_advantage_delta": float(np.mean(diffs)),
        "bootstrap_95ci": [float(ci_low), float(ci_high)],
        "finite_ensemble_rank_fraction": r_hat,
        "rank_position": f"{1 + num_geq}/{k + 1}",
    }


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered Kernel Alignment (Kornblith et al., ICML 2019) between [N, D1] and [N, D2] representations."""
    x_c = x - x.mean(axis=0, keepdims=True)
    y_c = y - y.mean(axis=0, keepdims=True)
    xt_y = x_c.T @ y_c
    xt_x = x_c.T @ x_c
    yt_y = y_c.T @ y_c
    num = float(np.sum(xt_y ** 2))
    den = float(np.sqrt(np.sum(xt_x ** 2) * np.sum(yt_y ** 2)))
    return num / max(den, 1e-12)


def summarize_seeds(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n_seeds": int(len(arr)),
    }
