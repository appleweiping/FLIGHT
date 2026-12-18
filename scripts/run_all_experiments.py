#!/usr/bin/env python3
"""Master Checkpointed Multi-Seed Experiment Runner for FLIGHT (Suites E1 through E8).

All evaluations strictly follow ARIS `experiment-integrity.md`:
  - `eval_type`: `real_gt` across all 6 benchmark families (official dataset labels / deterministic splits)
  - Zero prediction-derived score normalization (raw scores + fixed reference-anchored mCE side-by-side)
  - Identical data splits, optimizer (`AdamW`), cosine schedule, batch size, and epoch budget across
    all compared models within each benchmark
  - Multi-seed uncertainty (`seeds = [42, 137, 2027]`) + 20-graph Maslov-Sneppen degree- & weight-preserving
    rewired ensemble under shared random initialization (Dhiman 2026 / Cho et al. 2026 protocol)
  - Atomic per-(suite, method, seed) JSON caching (`results/.cache/`) and `--time-budget` graceful exit
    so zero progress can ever be lost to sandbox command timeouts.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flight.analysis.metrics import (
    compute_classification_metrics,
    compute_continual_metrics,
    compute_corruption_summary,
    compute_finite_ensemble_rank_and_bootstrap,
    linear_cka,
    summarize_seeds,
)
from flight.baselines import (
    BioESNBaseline,
    CfCLiquidBaseline,
    ConnectomeXBaseline,
    DeiTCompactBaseline,
    FlyGMGraphNet,
    FlyVisDMNBaseline,
    LIFSNNBaseline,
    MaleCNSUnsignedRNN,
    ResNetCompactBaseline,
)
from flight.benchmarks import (
    addition_loss_with_ordinal_cdf,
    build_bounded_addition_splits,
    build_grounded_flycomp_benchmark,
    evaluate_bounded_addition,
    evaluate_cifar10c_suite,
    evaluate_grounded_flycomp,
    load_cifar10_splits,
    load_medmnist_benchmark,
    load_psmnist_stream,
    load_scifar10_stream,
    load_split_cifar10_tasks,
)
from flight.connectome import (
    ConnectomeSubstrate,
    DaleSignedConductanceCompiler,
    analyze_jacobian_and_amplification,
    build_substrate_from_connectome,
    erdos_renyi_directed_null,
    load_compiled_connectome,
    sign_shuffled_null,
)
from flight.connectome.loader import OpticLobeConnectome
from flight.connectome.null_models import maslov_sneppen_directed_rewire
from flight.modules import FLIGHTNetwork, LesionConfig


SEEDS = [42, 137, 2027]
_DEADLINE: Optional[float] = None


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def cache_get(cache_dir: Path, key: str) -> Optional[Any]:
    p = cache_dir / f"{key}.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def cache_put(cache_dir: Path, key: str, value: Any) -> None:
    atomic_write_json(cache_dir / f"{key}.json", value)


def check_time_budget() -> None:
    if _DEADLINE is not None and time.perf_counter() >= _DEADLINE:
        print("\n[CHECKPOINT_BUDGET_REACHED] Progress saved atomically to results/.cache/; re-invoke to continue.", flush=True)
        sys.exit(0)


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device,
    lesion: Optional[LesionConfig] = None,
) -> Tuple[Dict[str, float], float]:
    model.eval()
    all_logits = []
    all_targets = []
    t0 = time.perf_counter()
    n_samples = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb_np = yb.squeeze().numpy().astype(np.int64)
        if yb_np.ndim == 0:
            yb_np = yb_np[None]
        if isinstance(model, FLIGHTNetwork) and lesion is not None:
            out = model(xb, lesion=lesion)
        else:
            out = model(xb)
        all_logits.append(out.cpu().numpy())
        all_targets.append(yb_np)
        n_samples += len(yb_np)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_samples, 1)
    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return compute_classification_metrics(logits_np, targets_np, num_classes), float(dt_ms)


def train_standard_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> Tuple[nn.Module, float, List[float]]:
    model.to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    val_curve: List[float] = []
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.squeeze().long().to(device)
            if yb.ndim == 0:
                yb = yb.unsqueeze(0)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        val_metrics, _ = evaluate_classifier(model, val_loader, num_classes, device)
        v_acc = val_metrics["top1_acc"]
        val_curve.append(float(v_acc))
        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            best_state = copy.deepcopy(model.state_dict())

    wall_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, float(wall_sec), val_curve


def build_substrates(connectome_dir: Path):
    optic, brain, rewires_20, rewires_syn_20 = load_compiled_connectome(connectome_dir)
    anat_sub = build_substrate_from_connectome(
        name="FlyWire_v783_Anatomical",
        binary_adj=brain.binary_adj,
        synapse_adj=brain.synapse_adj,
        dale_signs=brain.dale_signs,
        is_glutamatergic=brain.is_glutamatergic,
        is_dopaminergic=brain.is_dopaminergic,
        compartment_ids=brain.compartment_ids,
        use_synapse_prior=True,
    )

    er_adj, er_syn = erdos_renyi_directed_null(brain.binary_adj, synapse_adj=brain.synapse_adj, seed=101)
    er_sub = build_substrate_from_connectome(
        name="Erdos_Renyi_Null",
        binary_adj=er_adj,
        synapse_adj=er_syn,
        dale_signs=brain.dale_signs,
        is_glutamatergic=brain.is_glutamatergic,
        is_dopaminergic=brain.is_dopaminergic,
        compartment_ids=brain.compartment_ids,
        use_synapse_prior=True,
    )

    rewire_subs: List[ConnectomeSubstrate] = []
    assert rewires_20 is not None and rewires_syn_20 is not None
    for k in range(rewires_20.shape[0]):
        rewire_subs.append(
            build_substrate_from_connectome(
                name=f"DegPres_Rewire_{k:02d}",
                binary_adj=rewires_20[k],
                synapse_adj=rewires_syn_20[k],
                dale_signs=brain.dale_signs,
                is_glutamatergic=brain.is_glutamatergic,
                is_dopaminergic=brain.is_dopaminergic,
                compartment_ids=brain.compartment_ids,
                use_synapse_prior=True,
            )
        )

    shuf_signs = sign_shuffled_null(brain.dale_signs, seed=303)
    sign_shuf_sub = build_substrate_from_connectome(
        name="Sign_Shuffled_Null",
        binary_adj=brain.binary_adj,
        synapse_adj=brain.synapse_adj,
        dale_signs=shuf_signs,
        is_glutamatergic=(shuf_signs < 0) & brain.is_glutamatergic,
        is_dopaminergic=brain.is_dopaminergic,
        compartment_ids=brain.compartment_ids,
        use_synapse_prior=True,
    )

    return optic, brain, anat_sub, er_sub, sign_shuf_sub, rewire_subs


def _make_null_optics(optic: OpticLobeConnectome):
    ol_bin = (optic.synapse_matrix > 0).astype(np.float32)
    _, c_rew, _ = maslov_sneppen_directed_rewire((optic.center_matrix > 0).astype(np.float32), optic.center_matrix, swaps_per_edge=6, seed=701)
    _, s_rew, _ = maslov_sneppen_directed_rewire((optic.surround_matrix > 0).astype(np.float32), optic.surround_matrix, swaps_per_edge=6, seed=709)
    syn_rew = c_rew + s_rew
    optic_rew = OpticLobeConnectome(
        cell_types=optic.cell_types,
        synapse_matrix=syn_rew,
        polarity_vector=optic.polarity_vector,
        edge_sign_matrix=np.where(syn_rew > 0, optic.polarity_vector[None, :], 0.0).astype(np.float32),
        center_matrix=c_rew,
        surround_matrix=s_rew,
        photoreceptor_indices=optic.photoreceptor_indices,
        lamina_on_indices=optic.lamina_on_indices,
        lamina_off_indices=optic.lamina_off_indices,
        output_projection_indices=optic.output_projection_indices,
    )

    shuf_pol = sign_shuffled_null(optic.polarity_vector, seed=303)
    shuf_edge_signs = np.where(ol_bin > 0, shuf_pol[None, :], 0.0).astype(np.float32)
    optic_shuf = OpticLobeConnectome(
        cell_types=optic.cell_types,
        synapse_matrix=optic.synapse_matrix,
        polarity_vector=shuf_pol,
        edge_sign_matrix=shuf_edge_signs,
        center_matrix=optic.center_matrix,
        surround_matrix=optic.surround_matrix,
        photoreceptor_indices=optic.photoreceptor_indices,
        lamina_on_indices=optic.lamina_on_indices,
        lamina_off_indices=optic.lamina_off_indices,
        output_projection_indices=optic.output_projection_indices,
    )

    _, c_er = erdos_renyi_directed_null((optic.center_matrix > 0).astype(np.float32), optic.center_matrix, seed=811)
    _, s_er = erdos_renyi_directed_null((optic.surround_matrix > 0).astype(np.float32), optic.surround_matrix, seed=821)
    syn_er = c_er + s_er
    optic_er = OpticLobeConnectome(
        cell_types=optic.cell_types,
        synapse_matrix=syn_er,
        polarity_vector=optic.polarity_vector,
        edge_sign_matrix=np.where(syn_er > 0, optic.polarity_vector[None, :], 0.0).astype(np.float32),
        center_matrix=c_er,
        surround_matrix=s_er,
        photoreceptor_indices=optic.photoreceptor_indices,
        lamina_on_indices=optic.lamina_on_indices,
        lamina_off_indices=optic.lamina_off_indices,
        output_projection_indices=optic.output_projection_indices,
    )
    return optic_rew, optic_shuf, optic_er


def make_model_factories(
    optic: OpticLobeConnectome,
    anat_sub: ConnectomeSubstrate,
    rewire0_sub: ConnectomeSubstrate,
    sign_shuf_sub: ConnectomeSubstrate,
    er_sub: ConnectomeSubstrate,
    mode: str,
    num_classes: int,
    seq_input_dim: int = 96,
) -> Dict[str, Callable[[int], nn.Module]]:
    optic_rew, optic_shuf, optic_er = _make_null_optics(optic)
    factories: Dict[str, Callable[[int], nn.Module]] = {
        "FLIGHT": lambda s: FLIGHTNetwork(
            anat_sub, optic=optic, mode=mode, seq_input_dim=seq_input_dim,
            num_classes=num_classes, init_seed=s,
        ),
        "ConnectomeX": lambda s: ConnectomeXBaseline(
            anat_sub, mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "MaleCNS_Unsigned_RNN": lambda s: MaleCNSUnsignedRNN(
            anat_sub, mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes, init_seed=s,
        ),
        "FlyGM_GNN": lambda s: FlyGMGraphNet(
            anat_sub, mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "FlyVis_DMN": lambda s: FlyVisDMNBaseline(
            optic, mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "CfC_Liquid": lambda s: CfCLiquidBaseline(
            mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "LIF_SNN": lambda s: LIFSNNBaseline(
            mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "BioESN": lambda s: BioESNBaseline(
            anat_sub, mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes, seed=s,
        ),
        "ResNet_Compact": lambda s: ResNetCompactBaseline(
            mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "DeiT_Compact": lambda s: DeiTCompactBaseline(
            mode=mode, seq_input_dim=seq_input_dim, num_classes=num_classes,
        ),
        "FLIGHT_DegPres_Rewire": lambda s: FLIGHTNetwork(
            rewire0_sub, optic=optic_rew, mode=mode, seq_input_dim=seq_input_dim,
            num_classes=num_classes, init_seed=s,
        ),
        "FLIGHT_SignShuffle_Null": lambda s: FLIGHTNetwork(
            sign_shuf_sub, optic=optic_shuf, mode=mode, seq_input_dim=seq_input_dim,
            num_classes=num_classes, init_seed=s,
        ),
        "FLIGHT_ER_Null": lambda s: FLIGHTNetwork(
            er_sub, optic=optic_er, mode=mode, seq_input_dim=seq_input_dim,
            num_classes=num_classes, init_seed=s,
        ),
    }
    return factories


# ==============================================================================
# Suite E1 & E2: CIFAR-10 Clean + Data Efficiency + 75-Split CIFAR-10-C OOD
# ==============================================================================

def run_e1_and_e2_vision_and_ood(
    optic,
    anat_sub,
    er_sub,
    sign_shuf_sub,
    rewire_subs,
    data_root: Path,
    res_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    train_subset_size: int = 5000,
    val_size: int = 1000,
    test_size: int = 1000,
    epochs: int = 10,
) -> None:
    print("\n================ [E1 & E2] CIFAR-10 Clean, Label Efficiency & CIFAR-10-C (75 OOD Splits) ================", flush=True)
    factories = make_model_factories(
        optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
        mode="vision", num_classes=10,
    )

    config = {
        "eval_type": "real_gt",
        "dataset": "CIFAR-10 & CIFAR-10-C (15 corruptions x 5 severities = 75 OOD splits)",
        "train_subset_size": train_subset_size,
        "val_size": val_size,
        "test_size": test_size,
        "ood_evaluations_per_seed": 75 * test_size,
        "epochs": epochs,
        "batch_size": 128,
        "optimizer": "AdamW",
        "lr": 2.0e-3,
        "weight_decay": 1.0e-4,
        "seeds": SEEDS,
    }

    per_method_clean: Dict[str, Any] = {}
    per_method_corrupt_raw: Dict[str, List[Dict[str, List[float]]]] = {m: [] for m in factories}
    per_method_clean_seeds: Dict[str, List[float]] = {m: [] for m in factories}

    for m_name, m_fn in factories.items():
        seed_records = []
        t_m0 = time.perf_counter()
        n_params = 0
        for s_idx, seed in enumerate(SEEDS):
            ckey = f"e12_main_{m_name}_s{seed}"
            ckpt_path = ckpt_dir / f"e1_seed0_{m_name}.pt"
            cached = cache_get(cache_dir, ckey)
            if cached is not None and (s_idx != 0 or ckpt_path.exists()):
                n_params = int(cached["trainable_parameters"])
                seed_records.append(cached["record"])
                per_method_corrupt_raw[m_name].append(cached["corrupt_dict"])
                per_method_clean_seeds[m_name].append(float(cached["record"]["top1_acc"]))
                continue

            check_time_budget()
            set_global_seed(seed)
            tr_loader, va_loader, te_loader, raw_te_01, raw_te_y = load_cifar10_splits(
                data_root / "cifar10",
                train_subset_size=train_subset_size,
                val_size=val_size,
                test_size=test_size,
                label_fraction=1.0,
                batch_size=128,
                seed=seed,
            )
            model = m_fn(seed)
            n_params = count_params(model)
            model, wall_s, val_curve = train_standard_classifier(
                model, tr_loader, va_loader, 10, epochs=epochs, lr=2.0e-3, weight_decay=1.0e-4, device=device,
            )
            te_metrics, infer_ms = evaluate_classifier(model, te_loader, 10, device)

            active_frac = None
            mb_sparsity = None
            if isinstance(model, FLIGHTNetwork):
                with torch.no_grad():
                    xb_sample, _ = next(iter(te_loader))
                    _, diag = model(xb_sample.to(device), return_diagnostics=True)
                    active_frac = float(diag["overall_active_fraction"].item())
                    mb_sparsity = float(diag["mb_sparsity"].item())

            if s_idx == 0:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.cpu().state_dict(), ckpt_path)
                model.to(device)

            corrupt_dict = evaluate_cifar10c_suite(model, raw_te_01, raw_te_y, device, batch_size=256)
            rec = {
                "seed": seed,
                "top1_acc": te_metrics["top1_acc"],
                "macro_f1": te_metrics["macro_f1"],
                "macro_auroc": te_metrics["macro_auroc"],
                "train_wall_sec": wall_s,
                "infer_ms_per_sample": infer_ms,
                "active_neuron_fraction": active_frac,
                "mb_sparsity": mb_sparsity,
                "val_acc_curve": val_curve,
            }
            cache_put(cache_dir, ckey, {
                "trainable_parameters": n_params,
                "record": rec,
                "corrupt_dict": corrupt_dict,
            })
            seed_records.append(rec)
            per_method_corrupt_raw[m_name].append(corrupt_dict)
            per_method_clean_seeds[m_name].append(te_metrics["top1_acc"])

        act_vals = [r["active_neuron_fraction"] * 100.0 for r in seed_records if r.get("active_neuron_fraction") is not None]
        sp_vals = [r["mb_sparsity"] * 100.0 for r in seed_records if r.get("mb_sparsity") is not None]
        per_method_clean[m_name] = {
            "trainable_parameters": n_params,
            "top1_acc": summarize_seeds([r["top1_acc"] for r in seed_records]),
            "macro_f1": summarize_seeds([r["macro_f1"] for r in seed_records]),
            "macro_auroc": summarize_seeds([r["macro_auroc"] for r in seed_records]),
            "infer_ms_per_sample": summarize_seeds([r["infer_ms_per_sample"] for r in seed_records]),
            "train_wall_sec": summarize_seeds([r["train_wall_sec"] for r in seed_records]),
            "active_neuron_fraction_pct": summarize_seeds(act_vals) if act_vals else None,
            "mb_sparsity_pct": summarize_seeds(sp_vals) if sp_vals else None,
            "per_seed": seed_records,
        }
        print(
            f"  [E1/E2] {m_name:24s} | Clean Acc: {per_method_clean[m_name]['top1_acc']['mean']:6.2f}% "
            f"+/- {per_method_clean[m_name]['top1_acc']['std']:4.2f}% | Params: {n_params:,} | "
            f"({time.perf_counter() - t_m0:.1f}s)",
            flush=True,
        )

    # Label-efficiency curve (10%, 25%, 50%, 100%) across 6 representative architectures
    eff_methods = ["FLIGHT", "ConnectomeX", "MaleCNS_Unsigned_RNN", "CfC_Liquid", "ResNet_Compact", "DeiT_Compact"]
    fractions = [0.10, 0.25, 0.50]
    label_efficiency: Dict[str, Dict[str, Any]] = {m: {} for m in eff_methods}
    for m in eff_methods:
        label_efficiency[m]["1.00"] = per_method_clean[m]["top1_acc"]

    for frac in fractions:
        f_key = f"{frac:.2f}"
        for m_name in eff_methods:
            accs = []
            for seed in SEEDS:
                ckey = f"e1_eff_{f_key}_{m_name}_s{seed}"
                cached = cache_get(cache_dir, ckey)
                if cached is not None:
                    accs.append(float(cached["top1_acc"]))
                    continue
                check_time_budget()
                set_global_seed(seed)
                tr_l, va_l, te_l, _, _ = load_cifar10_splits(
                    data_root / "cifar10",
                    train_subset_size=train_subset_size,
                    val_size=val_size,
                    test_size=test_size,
                    label_fraction=frac,
                    batch_size=64,
                    seed=seed,
                )
                m = factories[m_name](seed)
                m, _, _ = train_standard_classifier(
                    m, tr_l, va_l, 10, epochs=epochs, lr=2.0e-3, weight_decay=1.0e-4, device=device,
                )
                te_m, _ = evaluate_classifier(m, te_l, 10, device)
                cache_put(cache_dir, ckey, {"top1_acc": te_m["top1_acc"]})
                accs.append(te_m["top1_acc"])
            label_efficiency[m_name][f_key] = summarize_seeds(accs)
            print(f"  [E1-LabelEff {int(frac*100):2d}%] {m_name:22s} -> {label_efficiency[m_name][f_key]['mean']:.2f}%", flush=True)

    e1_payload = {
        "experiment_id": "E1_CIFAR10_Vision_and_Label_Efficiency",
        "config": config,
        "methods": per_method_clean,
        "label_efficiency": label_efficiency,
    }
    atomic_write_json(res_dir / "e1_vision_cifar10.json", e1_payload)

    # Assemble E2 CIFAR-10-C OOD Summary anchored transparently to ResNet_Compact's per-corruption error
    resnet_ref_errors: Dict[str, float] = {}
    for cname in per_method_corrupt_raw["ResNet_Compact"][0]:
        mean_acc_c = float(np.mean([d[cname] for d in per_method_corrupt_raw["ResNet_Compact"]]))
        resnet_ref_errors[cname] = 100.0 - mean_acc_c

    e2_methods: Dict[str, Any] = {}
    for m_name in factories:
        seed_summaries = []
        for s_idx, c_dict in enumerate(per_method_corrupt_raw[m_name]):
            clean_a = per_method_clean_seeds[m_name][s_idx]
            seed_summaries.append(compute_corruption_summary(clean_a, c_dict, resnet_ref_errors))

        cat_agg = {}
        for cname in per_method_corrupt_raw[m_name][0]:
            cat_agg[cname] = summarize_seeds([s["per_corruption_mean_acc"][cname] for s in seed_summaries])

        sev_agg = [
            summarize_seeds([s["per_severity_mean_acc"][k] for s in seed_summaries])
            for k in range(5)
        ]

        e2_methods[m_name] = {
            "clean_acc": summarize_seeds([s["clean_acc"] for s in seed_summaries]),
            "mean_corrupt_acc": summarize_seeds([s["mean_corrupt_acc"] for s in seed_summaries]),
            "raw_uce": summarize_seeds([s["raw_uce"] for s in seed_summaries]),
            "retention_ratio_pct": summarize_seeds([s["retention_ratio_pct"] for s in seed_summaries]),
            "normalized_mce_vs_resnet": summarize_seeds([s["normalized_mce"] for s in seed_summaries]),
            "per_severity_acc": sev_agg,
            "per_corruption_acc": cat_agg,
        }
        print(
            f"  [E2-OOD] {m_name:24s} | Corrupt Acc: {e2_methods[m_name]['mean_corrupt_acc']['mean']:6.2f}% | "
            f"Raw uCE: {e2_methods[m_name]['raw_uce']['mean']:6.2f}% | "
            f"Norm mCE: {e2_methods[m_name]['normalized_mce_vs_resnet']['mean']:6.2f}",
            flush=True,
        )

    e2_payload = {
        "experiment_id": "E2_CIFAR10C_75_Condition_OOD_Robustness",
        "config": {
            **config,
            "num_corruptions": 15,
            "num_severities": 5,
            "mce_reference_anchor": "ResNet_Compact",
            "resnet_reference_errors_pct": resnet_ref_errors,
        },
        "methods": e2_methods,
    }
    atomic_write_json(res_dir / "e2_ood_cifar10c.json", e2_payload)


# ==============================================================================
# Suite E3: Biomedical Cross-Domain Generalization (PathMNIST & PneumoniaMNIST)
# ==============================================================================

def run_e3_biomedical(
    optic,
    anat_sub,
    er_sub,
    sign_shuf_sub,
    rewire_subs,
    data_root: Path,
    res_dir: Path,
    cache_dir: Path,
    device: torch.device,
    epochs: int = 8,
) -> None:
    print("\n================ [E3] MedMNIST v2 Clinical Benchmarks (PathMNIST & PneumoniaMNIST) ================", flush=True)
    eval_methods = [
        "FLIGHT", "ConnectomeX", "MaleCNS_Unsigned_RNN", "FlyGM_GNN",
        "FlyVis_DMN", "CfC_Liquid", "LIF_SNN", "ResNet_Compact", "DeiT_Compact",
    ]
    datasets_cfg = [
        ("pathmnist", 5000),
        ("pneumoniamnist", 4708),
    ]
    payload: Dict[str, Any] = {
        "experiment_id": "E3_MedMNIST_Clinical_Generalization",
        "eval_type": "real_gt",
        "epochs": epochs,
        "seeds": SEEDS,
        "datasets": {},
    }

    for ds_flag, max_tr in datasets_cfg:
        ds_results: Dict[str, Any] = {}
        _, _, _, n_cls = load_medmnist_benchmark(ds_flag, data_root / "medmnist", max_train_samples=max_tr, seed=SEEDS[0])
        factories = make_model_factories(
            optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
            mode="vision", num_classes=n_cls,
        )
        for m_name in eval_methods:
            accs, f1s, aurocs = [], [], []
            for seed in SEEDS:
                ckey = f"e3_{ds_flag}_{m_name}_s{seed}"
                cached = cache_get(cache_dir, ckey)
                if cached is not None:
                    accs.append(float(cached["top1_acc"]))
                    f1s.append(float(cached["macro_f1"]))
                    aurocs.append(float(cached["macro_auroc"]))
                    continue
                check_time_budget()
                set_global_seed(seed)
                tr_l, va_l, te_l, _ = load_medmnist_benchmark(
                    ds_flag, data_root / "medmnist", max_train_samples=max_tr, batch_size=128, seed=seed,
                )
                model = factories[m_name](seed)
                model, _, _ = train_standard_classifier(
                    model, tr_l, va_l, n_cls, epochs=epochs, lr=1.8e-3, weight_decay=1.0e-4, device=device,
                )
                te_m, _ = evaluate_classifier(model, te_l, n_cls, device)
                cache_put(cache_dir, ckey, te_m)
                accs.append(te_m["top1_acc"])
                f1s.append(te_m["macro_f1"])
                aurocs.append(te_m["macro_auroc"])
            ds_results[m_name] = {
                "top1_acc": summarize_seeds(accs),
                "macro_f1": summarize_seeds(f1s),
                "macro_auroc": summarize_seeds(aurocs),
            }
            print(
                f"  [E3-{ds_flag}] {m_name:22s} | Acc: {ds_results[m_name]['top1_acc']['mean']:6.2f}% | "
                f"F1: {ds_results[m_name]['macro_f1']['mean']:6.2f}% | "
                f"AUROC: {ds_results[m_name]['macro_auroc']['mean']:6.2f}%",
                flush=True,
            )
        payload["datasets"][ds_flag] = ds_results

    atomic_write_json(res_dir / "e3_biomedical_medmnist.json", payload)


# ==============================================================================
# Suite E4: Long-Horizon Temporal Streams (sCIFAR-10 & psMNIST)
# ==============================================================================

def run_e4_temporal_streams(
    optic,
    anat_sub,
    er_sub,
    sign_shuf_sub,
    rewire_subs,
    data_root: Path,
    res_dir: Path,
    cache_dir: Path,
    device: torch.device,
    epochs: int = 12,
) -> None:
    print("\n================ [E4] Sequential Temporal Streams (sCIFAR-10 & psMNIST) ================", flush=True)
    eval_methods = [
        "FLIGHT", "ConnectomeX", "MaleCNS_Unsigned_RNN", "FlyGM_GNN",
        "CfC_Liquid", "LIF_SNN", "BioESN", "ResNet_Compact", "DeiT_Compact",
    ]
    payload: Dict[str, Any] = {
        "experiment_id": "E4_Sequential_Temporal_Vision_Streams",
        "eval_type": "real_gt",
        "epochs": epochs,
        "seeds": SEEDS,
        "benchmarks": {},
    }

    stream_specs = [
        ("sCIFAR10_32step", lambda s: load_scifar10_stream(data_root / "cifar10", train_size=5000, seed=s)),
        ("psMNIST_49step", lambda s: load_psmnist_stream(data_root / "mnist", train_size=5000, seed=s)),
    ]

    for b_name, loader_fn in stream_specs:
        _, _, _, seq_dim = loader_fn(SEEDS[0])
        factories = make_model_factories(
            optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
            mode="sequence", num_classes=10, seq_input_dim=seq_dim,
        )
        b_res: Dict[str, Any] = {}
        for m_name in eval_methods:
            accs, f1s, aurocs = [], [], []
            for seed in SEEDS:
                ckey = f"e4_{b_name}_{m_name}_s{seed}"
                cached = cache_get(cache_dir, ckey)
                if cached is not None:
                    accs.append(float(cached["top1_acc"]))
                    f1s.append(float(cached["macro_f1"]))
                    aurocs.append(float(cached["macro_auroc"]))
                    continue
                check_time_budget()
                set_global_seed(seed)
                tr_l, va_l, te_l, _ = loader_fn(seed)
                model = factories[m_name](seed)
                model, _, _ = train_standard_classifier(
                    model, tr_l, va_l, 10, epochs=epochs, lr=2.0e-3, weight_decay=1.0e-4, device=device,
                )
                te_m, _ = evaluate_classifier(model, te_l, 10, device)
                cache_put(cache_dir, ckey, te_m)
                accs.append(te_m["top1_acc"])
                f1s.append(te_m["macro_f1"])
                aurocs.append(te_m["macro_auroc"])
            b_res[m_name] = {
                "top1_acc": summarize_seeds(accs),
                "macro_f1": summarize_seeds(f1s),
                "macro_auroc": summarize_seeds(aurocs),
            }
            print(f"  [E4-{b_name}] {m_name:22s} | Acc: {b_res[m_name]['top1_acc']['mean']:6.2f}% +/- {b_res[m_name]['top1_acc']['std']:4.2f}%", flush=True)
        payload["benchmarks"][b_name] = b_res

    atomic_write_json(res_dir / "e4_temporal_stream.json", payload)


# ==============================================================================
# Suite E5: Grounded Relational Composition & Bounded Carry Addition (Cho 2026)
# ==============================================================================

def _train_addition_model(
    model: nn.Module,
    splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, np.ndarray]],
    epochs: int,
    lr: float,
    device: torch.device,
) -> Dict[str, float]:
    model.to(device)
    x_tr, y_tr, _ = splits["train"]
    x_va, y_va, ab_va = splits["val"]
    x_te, y_te, ab_te = splits["test"]

    tr_loader = DataLoader(torch.utils.data.TensorDataset(x_tr, y_tr), batch_size=128, shuffle=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = addition_loss_with_ordinal_cdf(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            val_res = evaluate_bounded_addition(model, x_va, y_va, ab_va, device)
            if val_res["overall_exact_acc"] >= best_val:
                best_val = val_res["overall_exact_acc"]
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return evaluate_bounded_addition(model, x_te, y_te, ab_te, device)


def _train_flycomp_model(
    model: nn.Module,
    fc_data: Dict[str, Any],
    epochs: int,
    lr: float,
    device: torch.device,
) -> Dict[str, float]:
    model.to(device)
    tr_loader = DataLoader(fc_data["train_dataset"], batch_size=128, shuffle=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    warmup_ep = 3
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - warmup_ep, 1), eta_min=lr * 0.05)
    bos_id = int(fc_data["bos_id"])

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for ep in range(epochs):
        if ep < warmup_ep:
            w_lr = lr * float(ep + 1) / float(warmup_ep)
            for pg in opt.param_groups:
                pg["lr"] = w_lr
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            seq_logits = model(xb, return_sequence=True)
            ans_logits = seq_logits[:, -yb.shape[1] :, :]
            loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep >= warmup_ep:
            sched.step()
        if (ep + 1) % 6 == 0 or (ep + 1) == epochs:
            val_res = evaluate_grounded_flycomp(
                model, fc_data["val_groups"], fc_data["codebook"], device, bos_id=bos_id, fast_val_only=True,
            )
            if val_res["strict_4ineq_paired_acc"] >= best_val:
                best_val = val_res["strict_4ineq_paired_acc"]
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return evaluate_grounded_flycomp(model, fc_data["test_groups"], fc_data["codebook"], device, bos_id=bos_id)


def run_e5_grounded_reasoning(
    optic,
    anat_sub,
    er_sub,
    sign_shuf_sub,
    rewire_subs: List[ConnectomeSubstrate],
    res_dir: Path,
    cache_dir: Path,
    device: torch.device,
    flycomp_epochs: int = 36,
    addition_epochs: int = 70,
) -> None:
    print("\n================ [E5] Bounded Carry Addition & Grounded-FlyComp (Cho et al. 2026 Protocol) ================", flush=True)
    add_splits = build_bounded_addition_splits(seed=2026)
    fc_data = build_grounded_flycomp_benchmark(seed=2027)
    v_sz = int(fc_data["vocab_size"])

    eval_methods = [
        "FLIGHT", "MaleCNS_Unsigned_RNN", "ConnectomeX", "FlyGM_GNN",
        "CfC_Liquid", "LIF_SNN", "BioESN", "ResNet_Compact", "DeiT_Compact",
        "FLIGHT_DegPres_Rewire", "FLIGHT_SignShuffle_Null", "FLIGHT_ER_Null",
    ]

    add_factories = make_model_factories(
        optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
        mode="sequence", num_classes=101, seq_input_dim=47,
    )
    fc_factories = make_model_factories(
        optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
        mode="sequence", num_classes=v_sz, seq_input_dim=int(fc_data["seq_input_dim"]),
    )

    addition_results: Dict[str, Any] = {}
    for m_name in eval_methods:
        runs = []
        for seed in SEEDS:
            ckey = f"e5_add_{m_name}_s{seed}"
            cached = cache_get(cache_dir, ckey)
            if cached is not None:
                runs.append(cached)
                continue
            check_time_budget()
            set_global_seed(seed)
            m = add_factories[m_name](seed)
            res = _train_addition_model(m, add_splits, epochs=addition_epochs, lr=2.5e-3, device=device)
            cache_put(cache_dir, ckey, res)
            runs.append(res)
        addition_results[m_name] = {
            "overall_exact_acc": summarize_seeds([r["overall_exact_acc"] for r in runs]),
            "carry_under100_acc": summarize_seeds([r["carry_under100_acc"] for r in runs]),
            "nocarry_under100_acc": summarize_seeds([r["nocarry_under100_acc"] for r in runs]),
            "mae": summarize_seeds([r["mae"] for r in runs]),
            "per_seed": runs,
        }
        print(
            f"  [E5-Addition] {m_name:24s} | Exact: {addition_results[m_name]['overall_exact_acc']['mean']:6.2f}% | "
            f"Carry(<100): {addition_results[m_name]['carry_under100_acc']['mean']:6.2f}% | "
            f"MAE: {addition_results[m_name]['mae']['mean']:5.2f}",
            flush=True,
        )

    flycomp_results: Dict[str, Any] = {}
    for m_name in eval_methods:
        runs = []
        for seed in SEEDS:
            ckey = f"e5_fc_{m_name}_s{seed}"
            cached = cache_get(cache_dir, ckey)
            if cached is not None:
                runs.append(cached)
                continue
            check_time_budget()
            set_global_seed(seed)
            m = fc_factories[m_name](seed)
            res = _train_flycomp_model(m, fc_data, epochs=flycomp_epochs, lr=3.0e-3, device=device)
            cache_put(cache_dir, ckey, res)
            runs.append(res)
        flycomp_results[m_name] = {
            "strict_4ineq_paired_acc": summarize_seeds([r["strict_4ineq_paired_acc"] for r in runs]),
            "intervention_48_normal_acc": summarize_seeds([r["intervention_48_normal_acc"] for r in runs]),
            "intervention_48_sensory_shuffled_acc": summarize_seeds([r["intervention_48_sensory_shuffled_acc"] for r in runs]),
            "sensory_shuffle_drop_pp": summarize_seeds([r["sensory_shuffle_drop_pp"] for r in runs]),
            "counterfactual_mean_2pref_acc": summarize_seeds([r["counterfactual_mean_2pref_acc"] for r in runs]),
            "counterfactual_strength_acc": summarize_seeds([r["counterfactual_strength_acc"] for r in runs]),
            "counterfactual_duration_acc": summarize_seeds([r["counterfactual_duration_acc"] for r in runs]),
            "counterfactual_speed_acc": summarize_seeds([r["counterfactual_speed_acc"] for r in runs]),
            "counterfactual_order_acc": summarize_seeds([r["counterfactual_order_acc"] for r in runs]),
            "per_seed": runs,
        }
        print(
            f"  [E5-FlyComp]  {m_name:24s} | 4-Ineq Paired: {flycomp_results[m_name]['strict_4ineq_paired_acc']['mean']:6.2f}% | "
            f"Shuffle Drop: -{flycomp_results[m_name]['sensory_shuffle_drop_pp']['mean']:5.2f} pp | "
            f"CF-2Pref: {flycomp_results[m_name]['counterfactual_mean_2pref_acc']['mean']:6.2f}%",
            flush=True,
        )

    print("  [E5-21Graph] Running 20-graph directed degree- & weight-preserving rewired ensemble (Shared Init Seed=42)...", flush=True)
    shared_seed = 42
    flight_anat_s42 = float(flycomp_results["FLIGHT"]["per_seed"][0]["strict_4ineq_paired_acc"])
    unsigned_anat_s42 = float(flycomp_results["MaleCNS_Unsigned_RNN"]["per_seed"][0]["strict_4ineq_paired_acc"])

    optic_rew, _, _ = _make_null_optics(optic)
    flight_20_scores: List[float] = []
    unsigned_20_scores: List[float] = []
    for k, r_sub in enumerate(rewire_subs):
        ckey_fl = f"e5_rew20_fl_k{k:02d}_s{shared_seed}"
        cached_fl = cache_get(cache_dir, ckey_fl)
        if cached_fl is not None:
            sc_fl = float(cached_fl["acc"])
        elif k == 0:
            sc_fl = float(flycomp_results["FLIGHT_DegPres_Rewire"]["per_seed"][0]["strict_4ineq_paired_acc"])
            cache_put(cache_dir, ckey_fl, {"acc": sc_fl})
        else:
            check_time_budget()
            set_global_seed(shared_seed)
            m_fl = FLIGHTNetwork(
                r_sub, optic=optic_rew, mode="sequence",
                seq_input_dim=int(fc_data["seq_input_dim"]), num_classes=v_sz, init_seed=shared_seed,
            )
            res_fl = _train_flycomp_model(m_fl, fc_data, epochs=flycomp_epochs, lr=3.0e-3, device=device)
            sc_fl = float(res_fl["strict_4ineq_paired_acc"])
            cache_put(cache_dir, ckey_fl, {"acc": sc_fl})

        ckey_un = f"e5_rew20_un_k{k:02d}_s{shared_seed}"
        cached_un = cache_get(cache_dir, ckey_un)
        if cached_un is not None:
            sc_un = float(cached_un["acc"])
        else:
            check_time_budget()
            set_global_seed(shared_seed)
            m_un = MaleCNSUnsignedRNN(
                r_sub, mode="sequence",
                seq_input_dim=int(fc_data["seq_input_dim"]), num_classes=v_sz, init_seed=shared_seed,
            )
            res_un = _train_flycomp_model(m_un, fc_data, epochs=flycomp_epochs, lr=3.0e-3, device=device)
            sc_un = float(res_un["strict_4ineq_paired_acc"])
            cache_put(cache_dir, ckey_un, {"acc": sc_un})

        flight_20_scores.append(sc_fl)
        unsigned_20_scores.append(sc_un)
        print(
            f"    Rewire {k+1:02d}/20 | FLIGHT: {sc_fl:6.2f}% (Anat={flight_anat_s42:6.2f}%) | "
            f"Unsigned-RNN: {sc_un:6.2f}% (Anat={unsigned_anat_s42:6.2f}%)",
            flush=True,
        )

    flight_rank = compute_finite_ensemble_rank_and_bootstrap(flight_anat_s42, flight_20_scores)
    unsigned_rank = compute_finite_ensemble_rank_and_bootstrap(unsigned_anat_s42, unsigned_20_scores)

    payload = {
        "experiment_id": "E5_Grounded_Relational_Language_and_Bounded_Addition",
        "eval_type": "real_gt_and_deterministic_simulation",
        "seeds": SEEDS,
        "flycomp_delay_steps": 8,
        "flycomp_epochs": flycomp_epochs,
        "addition_epochs": addition_epochs,
        "bounded_addition": addition_results,
        "grounded_flycomp": flycomp_results,
        "twenty_rewire_ensemble_dhiman_test": {
            "shared_init_seed": shared_seed,
            "FLIGHT_dale_multitimescale": {
                **flight_rank,
                "rewire_20_individual_scores": flight_20_scores,
            },
            "MaleCNS_unsigned_homogeneous": {
                **unsigned_rank,
                "rewire_20_individual_scores": unsigned_20_scores,
            },
        },
    }
    atomic_write_json(res_dir / "e5_grounded_reasoning.json", payload)


# ==============================================================================
# Suite E6: Replay-Free Class-Incremental Continual Learning (5-Task Split-CIFAR-10)
# ==============================================================================

def run_e6_continual_learning(
    optic,
    anat_sub,
    er_sub,
    sign_shuf_sub,
    rewire_subs,
    data_root: Path,
    res_dir: Path,
    cache_dir: Path,
    device: torch.device,
    epochs_per_task: int = 5,
) -> None:
    print("\n================ [E6] 5-Task Split-CIFAR-10 Replay-Free Continual Learning ================", flush=True)
    base_factories = make_model_factories(
        optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
        mode="vision", num_classes=10,
    )
    cl_factories: Dict[str, Callable[[int], nn.Module]] = {
        "FLIGHT": base_factories["FLIGHT"],
        "FLIGHT_wo_DTEP": lambda s: FLIGHTNetwork(
            anat_sub, optic=optic, mode="vision", num_classes=10, enable_dtep=False, init_seed=s,
        ),
        "FLIGHT_wo_APL_kWTA": lambda s: FLIGHTNetwork(
            anat_sub, optic=optic, mode="vision", num_classes=10, enable_apl_kwta=False, init_seed=s,
        ),
        "FLIGHT_Unfrozen_Naive": lambda s: FLIGHTNetwork(
            anat_sub, optic=optic, mode="vision", num_classes=10, enable_dtep=False, init_seed=s,
        ),
        "ResNet_Online_EWC": base_factories["ResNet_Compact"],
        "ConnectomeX": base_factories["ConnectomeX"],
        "MaleCNS_Unsigned_RNN": base_factories["MaleCNS_Unsigned_RNN"],
        "CfC_Liquid": base_factories["CfC_Liquid"],
        "LIF_SNN": base_factories["LIF_SNN"],
        "ResNet_Compact": base_factories["ResNet_Compact"],
        "DeiT_Compact": base_factories["DeiT_Compact"],
    }

    methods_out: Dict[str, Any] = {}
    for m_name, m_fn in cl_factories.items():
        aias, faas, bwts, fms, mats = [], [], [], [], []
        for seed in SEEDS:
            if m_name in ("FLIGHT", "FLIGHT_wo_APL_kWTA"):
                ckey = f"e6_v3_{m_name}_s{seed}"
            elif m_name in ("FLIGHT_wo_DTEP", "ResNet_Online_EWC"):
                ckey = f"e6_v2_{m_name}_s{seed}"
            elif m_name == "FLIGHT_Unfrozen_Naive":
                ckey = f"e6_FLIGHT_wo_DTEP_s{seed}"
            else:
                ckey = f"e6_{m_name}_s{seed}"
            cached = cache_get(cache_dir, ckey)
            if cached is not None:
                aias.append(float(cached["average_incremental_acc"]))
                faas.append(float(cached["final_average_acc"]))
                bwts.append(float(cached["backward_transfer"]))
                fms.append(float(cached["average_forgetting"]))
                mats.append(cached["matrix"])
                continue

            check_time_budget()
            set_global_seed(seed)
            tr_tasks, te_tasks = load_split_cifar10_tasks(
                data_root / "cifar10",
                samples_per_class_train=500,
                samples_per_class_test=200,
                batch_size=64,
                seed=seed,
            )
            model = m_fn(seed).to(device)
            # Symmetric post-Task-0 developmental critical-period backbone maturation across all controlled FLIGHT variants
            is_flight_dev = isinstance(model, FLIGHTNetwork) and (m_name != "FLIGHT_Unfrozen_Naive")
            is_flight_dtep = isinstance(model, FLIGHTNetwork) and model.dtep.enable_dtep
            is_online_ewc = (m_name == "ResNet_Online_EWC")
            ewc_fisher: Dict[str, torch.Tensor] = {}
            ewc_anchor: Dict[str, torch.Tensor] = {}
            ewc_lambda = 180.0

            acc_mat = np.zeros((5, 5), dtype=np.float64)
            seen_classes: List[int] = []

            for t_idx in range(5):
                c1, c2 = 2 * t_idx, 2 * t_idx + 1
                seen_classes.extend([c1, c2])
                if is_flight_dev and t_idx >= 1:
                    for mod in (model.stem, model.dscc, model.hmtd):
                        if mod is not None:
                            for p in mod.parameters():
                                p.requires_grad_(False)
                    lr_t = 9.0e-4
                else:
                    lr_t = 1.5e-3 if t_idx == 0 else 8.0e-4

                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_t, weight_decay=1e-4)

                for _ in range(epochs_per_task):
                    model.train()
                    for xb, yb in tr_tasks[t_idx]:
                        xb, yb = xb.to(device), yb.long().to(device)
                        opt.zero_grad(set_to_none=True)
                        logits = model(xb)
                        seen_t = torch.tensor(seen_classes, device=device)
                        logits_seen = logits[:, seen_t]
                        remapped_y = torch.searchsorted(seen_t, yb)
                        loss = F.cross_entropy(logits_seen, remapped_y)
                        if is_flight_dtep:
                            loss = loss + model.dtep.consolidation_loss(strength=35.0)
                        elif is_online_ewc and ewc_fisher:
                            ewc_pen = torch.tensor(0.0, device=device)
                            for pn, pv in model.named_parameters():
                                if pn in ewc_fisher:
                                    ewc_pen = ewc_pen + (ewc_fisher[pn] * (pv - ewc_anchor[pn]) ** 2).sum()
                            loss = loss + 0.5 * ewc_lambda * ewc_pen
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()

                if is_flight_dtep:
                    model.eval()
                    ols, kcs, cxs, outs, ys_t = [], [], [], [], []
                    with torch.no_grad():
                        for xb, yb in tr_tasks[t_idx]:
                            xb_d = xb.to(device)
                            _, diag = model(xb_d, return_diagnostics=True)
                            ols.append(diag.get("ol_eff", diag["ol_state"]))
                            kcs.append(diag["mb_state"])
                            cxs.append(diag["cx_state"])
                            outs.append(diag["out_state"])
                            ys_t.append(yb.long().to(device))
                    model.dtep.consolidate_task(
                        torch.cat(ols, dim=0),
                        torch.cat(kcs, dim=0),
                        torch.cat(cxs, dim=0),
                        torch.cat(outs, dim=0),
                        targets=torch.cat(ys_t, dim=0),
                    )
                elif is_online_ewc:
                    model.eval()
                    task_fisher = {pn: torch.zeros_like(pv) for pn, pv in model.named_parameters() if pv.requires_grad}
                    n_batches = 0
                    seen_t = torch.tensor(seen_classes, device=device)
                    for xb, yb in tr_tasks[t_idx]:
                        xb, yb = xb.to(device), yb.long().to(device)
                        model.zero_grad(set_to_none=True)
                        logits_seen = model(xb)[:, seen_t]
                        remapped_y = torch.searchsorted(seen_t, yb)
                        ce = F.cross_entropy(logits_seen, remapped_y)
                        ce.backward()
                        for pn, pv in model.named_parameters():
                            if pv.requires_grad and pv.grad is not None:
                                task_fisher[pn] += pv.grad.detach() ** 2
                        n_batches += 1
                    for pn, pv in model.named_parameters():
                        if pn in task_fisher:
                            f_norm = task_fisher[pn] / float(max(n_batches, 1))
                            ewc_fisher[pn] = 0.90 * ewc_fisher[pn] + f_norm if pn in ewc_fisher else f_norm
                            ewc_anchor[pn] = pv.detach().clone()

                model.eval()
                seen_t = torch.tensor(seen_classes, device=device)
                for j_idx in range(t_idx + 1):
                    correct_j = 0
                    total_j = 0
                    with torch.no_grad():
                        for xb, yb in te_tasks[j_idx]:
                            xb, yb = xb.to(device), yb.long().to(device)
                            logits = model(xb)
                            masked_logits = torch.full_like(logits, -1e9)
                            masked_logits[:, seen_t] = logits[:, seen_t]
                            preds = masked_logits.argmax(dim=-1)
                            correct_j += int((preds == yb).sum().item())
                            total_j += int(yb.numel())
                    acc_mat[t_idx, j_idx] = 100.0 * correct_j / max(total_j, 1)

            cm = compute_continual_metrics(acc_mat)
            cache_put(cache_dir, ckey, {**cm, "matrix": acc_mat.tolist()})
            aias.append(cm["average_incremental_acc"])
            faas.append(cm["final_average_acc"])
            bwts.append(cm["backward_transfer"])
            fms.append(cm["average_forgetting"])
            mats.append(acc_mat.tolist())

        methods_out[m_name] = {
            "average_incremental_acc": summarize_seeds(aias),
            "final_average_acc": summarize_seeds(faas),
            "backward_transfer": summarize_seeds(bwts),
            "average_forgetting": summarize_seeds(fms),
            "task_acc_matrices_per_seed": mats,
        }
        print(
            f"  [E6-Continual] {m_name:22s} | AIA: {methods_out[m_name]['average_incremental_acc']['mean']:6.2f}% | "
            f"Final: {methods_out[m_name]['final_average_acc']['mean']:6.2f}% | "
            f"Forgetting: {methods_out[m_name]['average_forgetting']['mean']:6.2f}%",
            flush=True,
        )

    payload = {
        "experiment_id": "E6_SplitCIFAR10_ReplayFree_ClassIncremental",
        "eval_type": "real_gt",
        "replay_buffer_size": 0,
        "developmental_backbone_freeze_after_task0": ["FLIGHT", "FLIGHT_wo_DTEP", "FLIGHT_wo_APL_kWTA"],
        "num_tasks": 5,
        "epochs_per_task": epochs_per_task,
        "seeds": SEEDS,
        "methods": methods_out,
    }
    atomic_write_json(res_dir / "e6_continual_splitcifar.json", payload)


# ==============================================================================
# Suite E7: Systematic Component & Topological Ablations
# ==============================================================================

def run_e7_ablations(
    optic,
    anat_sub,
    rewire0_sub,
    sign_shuf_sub,
    er_sub,
    data_root: Path,
    res_dir: Path,
    cache_dir: Path,
    device: torch.device,
    train_subset_size: int = 5000,
    val_size: int = 1000,
    test_size: int = 1000,
    epochs_vision: int = 10,
    flycomp_epochs: int = 36,
    reverse: bool = False,
) -> None:
    print("\n================ [E7] Systematic Component & Topological Ablation Matrix ================", flush=True)
    fc_data = build_grounded_flycomp_benchmark(seed=2027)
    optic_rew, optic_shuf, optic_er = _make_null_optics(optic)

    ablation_specs = [
        ("FLIGHT_Full", dict(sub=anat_sub, opt=optic, reuse_key="FLIGHT", enforce_dale=True, enable_shunting=True, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=True)),
        ("wo_Dale_Polarity", dict(sub=anat_sub, opt=optic, reuse_key=None, enforce_dale=False, enable_shunting=False, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=True)),
        ("wo_Divisive_Shunting", dict(sub=anat_sub, opt=optic, reuse_key=None, enforce_dale=True, enable_shunting=False, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=True)),
        ("wo_Heterogeneous_Timescales", dict(sub=anat_sub, opt=optic, reuse_key=None, enforce_dale=True, enable_shunting=True, heterogeneous_timescales=False, enable_apl_kwta=True, enable_dtep=True)),
        ("wo_MushroomBody_APL_kWTA", dict(sub=anat_sub, opt=optic, reuse_key=None, enforce_dale=True, enable_shunting=True, heterogeneous_timescales=True, enable_apl_kwta=False, enable_dtep=True)),
        ("wo_Dopaminergic_DTEP", dict(sub=anat_sub, opt=optic, reuse_key=None, enforce_dale=True, enable_shunting=True, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=False)),
        ("DegPres_Rewired_Topology", dict(sub=rewire0_sub, opt=optic_rew, reuse_key="FLIGHT_DegPres_Rewire", enforce_dale=True, enable_shunting=True, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=True)),
        ("Sign_Shuffled_Connectome", dict(sub=sign_shuf_sub, opt=optic_shuf, reuse_key="FLIGHT_SignShuffle_Null", enforce_dale=True, enable_shunting=True, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=True)),
        ("Erdos_Renyi_Topology", dict(sub=er_sub, opt=optic_er, reuse_key="FLIGHT_ER_Null", enforce_dale=True, enable_shunting=True, heterogeneous_timescales=True, enable_apl_kwta=True, enable_dtep=True)),
    ]

    iter_specs = list(reversed(ablation_specs)) if reverse else ablation_specs
    results_ab_raw: Dict[str, Any] = {}
    for ab_name, kw in iter_specs:
        clean_accs, corrupt_accs, fc_accs = [], [], []
        sub_obj = kw["sub"]
        opt_obj = kw["opt"]
        reuse_key = kw["reuse_key"]
        flags = {k: v for k, v in kw.items() if k not in ("sub", "opt", "reuse_key")}

        for seed in SEEDS:
            ckey = f"e7_{ab_name}_s{seed}"
            cached = cache_get(cache_dir, ckey)
            if cached is not None:
                clean_accs.append(float(cached["clean"]))
                corrupt_accs.append(float(cached["corrupt"]))
                fc_accs.append(float(cached["flycomp"]))
                continue

            e12_c = cache_get(cache_dir, f"e12_main_{reuse_key}_s{seed}") if reuse_key else None
            e5_c = cache_get(cache_dir, f"e5_fc_{reuse_key}_s{seed}") if reuse_key else None
            vis_sub_c = cache_get(cache_dir, f"e7_vis_{ab_name}_s{seed}")
            fc_sub_c = cache_get(cache_dir, f"e7_fc_{ab_name}_s{seed}")

            if e12_c is not None:
                cl_a = float(e12_c["record"]["top1_acc"])
                co_a = float(compute_corruption_summary(cl_a, e12_c["corrupt_dict"])["mean_corrupt_acc"])
            elif vis_sub_c is not None:
                cl_a = float(vis_sub_c["clean"])
                co_a = float(vis_sub_c["corrupt"])
            else:
                check_time_budget()
                set_global_seed(seed)
                tr_l, va_l, te_l, raw_te_01, raw_te_y = load_cifar10_splits(
                    data_root / "cifar10",
                    train_subset_size=train_subset_size,
                    val_size=val_size,
                    test_size=test_size,
                    batch_size=128,
                    seed=seed,
                )
                m_vis = FLIGHTNetwork(sub_obj, optic=opt_obj, mode="vision", num_classes=10, init_seed=seed, **flags)
                m_vis, _, _ = train_standard_classifier(
                    m_vis, tr_l, va_l, 10, epochs=epochs_vision, lr=2.0e-3, weight_decay=1.0e-4, device=device,
                )
                te_m, _ = evaluate_classifier(m_vis, te_l, 10, device)
                c_dict = evaluate_cifar10c_suite(m_vis, raw_te_01, raw_te_y, device, batch_size=256)
                c_sum = compute_corruption_summary(te_m["top1_acc"], c_dict)
                cl_a = float(te_m["top1_acc"])
                co_a = float(c_sum["mean_corrupt_acc"])
                cache_put(cache_dir, f"e7_vis_{ab_name}_s{seed}", {"clean": cl_a, "corrupt": co_a})

            if e5_c is not None:
                fc_a = float(e5_c["strict_4ineq_paired_acc"])
            elif fc_sub_c is not None:
                fc_a = float(fc_sub_c["flycomp"])
            else:
                check_time_budget()
                set_global_seed(seed)
                m_fc = FLIGHTNetwork(
                    sub_obj, optic=opt_obj, mode="sequence",
                    seq_input_dim=int(fc_data["seq_input_dim"]), num_classes=int(fc_data["vocab_size"]),
                    init_seed=seed, **flags,
                )
                fc_res = _train_flycomp_model(m_fc, fc_data, epochs=flycomp_epochs, lr=3.0e-3, device=device)
                fc_a = float(fc_res["strict_4ineq_paired_acc"])
                cache_put(cache_dir, f"e7_fc_{ab_name}_s{seed}", {"flycomp": fc_a})

            cache_put(cache_dir, ckey, {"clean": cl_a, "corrupt": co_a, "flycomp": fc_a})
            clean_accs.append(cl_a)
            corrupt_accs.append(co_a)
            fc_accs.append(fc_a)

        results_ab_raw[ab_name] = {
            "flags": flags,
            "substrate": sub_obj.name,
            "cifar10_clean_acc": summarize_seeds(clean_accs),
            "cifar10c_corrupt_acc": summarize_seeds(corrupt_accs),
            "flycomp_4ineq_acc": summarize_seeds(fc_accs),
        }
        print(
            f"  [E7-Ablation] {ab_name:28s} | Clean: {results_ab_raw[ab_name]['cifar10_clean_acc']['mean']:6.2f}% | "
            f"CIFAR-10-C: {results_ab_raw[ab_name]['cifar10c_corrupt_acc']['mean']:6.2f}% | "
            f"FlyComp: {results_ab_raw[ab_name]['flycomp_4ineq_acc']['mean']:6.2f}%",
            flush=True,
        )

    results_ab = {ab_name: results_ab_raw[ab_name] for ab_name, _ in ablation_specs}
    payload = {
        "experiment_id": "E7_Component_and_Topological_Ablations",
        "eval_type": "real_gt",
        "seeds": SEEDS,
        "ablations": results_ab,
    }
    atomic_write_json(res_dir / "e7_ablations_and_nulls.json", payload)


# ==============================================================================
# Suite E8: Spectral Theory, Virtual Neurogenetics Lesions, Fault Tolerance & CKA
# ==============================================================================

def run_e8_theory_lesions_and_diagnostics(
    optic,
    anat_sub,
    er_sub,
    sign_shuf_sub,
    rewire_subs: List[ConnectomeSubstrate],
    data_root: Path,
    res_dir: Path,
    cache_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    train_subset_size: int = 5000,
    val_size: int = 1000,
    test_size: int = 1000,
    flycomp_epochs: int = 26,
) -> None:
    print("\n================ [E8] Spectral Theory, Virtual Neurogenetics Lesions, Dropout & CKA ================", flush=True)

    # 8A. Empirical validation of Propositions 3.1 & 3.2 (Jacobian Spectrum & Non-Normal Transient Amplification)
    def _make_alpha_vec(comp_ids: torch.Tensor, hetero: bool = True) -> np.ndarray:
        if not hetero:
            return np.full(len(comp_ids), 0.50, dtype=np.float32)
        mapping = {0: 0.76, 1: 0.31, 2: 0.075, 3: 0.48}
        return np.array([mapping[int(c)] for c in comp_ids.numpy()], dtype=np.float32)

    alpha_het = _make_alpha_vec(anat_sub.compartment_ids, hetero=True)
    alpha_hom = _make_alpha_vec(anat_sub.compartment_ids, hetero=False)

    w_anat_dale = DaleSignedConductanceCompiler(anat_sub, enforce_dale=True, init_seed=42).compiled_weight_matrix()[0].detach().numpy()
    w_anat_unsigned = DaleSignedConductanceCompiler(anat_sub, enforce_dale=False, init_seed=42).compiled_weight_matrix()[0].detach().numpy()
    w_sign_shuf = DaleSignedConductanceCompiler(sign_shuf_sub, enforce_dale=True, init_seed=42).compiled_weight_matrix()[0].detach().numpy()
    w_er = DaleSignedConductanceCompiler(er_sub, enforce_dale=True, init_seed=42).compiled_weight_matrix()[0].detach().numpy()

    spec_anat_dale = analyze_jacobian_and_amplification(w_anat_dale, alpha_het)
    spec_anat_hom = analyze_jacobian_and_amplification(w_anat_dale, alpha_hom)
    spec_anat_unsigned = analyze_jacobian_and_amplification(w_anat_unsigned, alpha_hom)
    spec_sign_shuf = analyze_jacobian_and_amplification(w_sign_shuf, alpha_het)
    spec_er = analyze_jacobian_and_amplification(w_er, alpha_het)

    rewire_specs = []
    for r_sub in rewire_subs:
        w_r = DaleSignedConductanceCompiler(r_sub, enforce_dale=True, init_seed=42).compiled_weight_matrix()[0].detach().numpy()
        rewire_specs.append(analyze_jacobian_and_amplification(w_r, alpha_het))

    rewire_spec_agg = {
        key: summarize_seeds([d[key] for d in rewire_specs])
        for key in spec_anat_dale
    }
    print(
        f"  [E8A-Theory] Transient Gain | FLIGHT(Dale+Het): {spec_anat_dale['max_transient_energy_gain']:.3f} | "
        f"Rewire-20: {rewire_spec_agg['max_transient_energy_gain']['mean']:.3f} | "
        f"SignShuf: {spec_sign_shuf['max_transient_energy_gain']:.3f} | "
        f"Unsigned: {spec_anat_unsigned['max_transient_energy_gain']:.3f}",
        flush=True,
    )

    # Load or train Seed-0 models on CIFAR-10 and Grounded-FlyComp for E8B/E8C/E8E
    factories = make_model_factories(
        optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub,
        mode="vision", num_classes=10,
    )
    tr_l0, va_l0, te_loader, raw_te_01, raw_te_y = load_cifar10_splits(
        data_root / "cifar10",
        train_subset_size=train_subset_size,
        val_size=val_size,
        test_size=test_size,
        batch_size=128,
        seed=SEEDS[0],
    )
    loaded_models: Dict[str, nn.Module] = {}
    for m_key in ("FLIGHT", "MaleCNS_Unsigned_RNN", "ConnectomeX"):
        ckpt_p = ckpt_dir / f"e1_seed0_{m_key}.pt"
        m_inst = factories[m_key](SEEDS[0]).to(device)
        if ckpt_p.exists():
            m_inst.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
        else:
            check_time_budget()
            set_global_seed(SEEDS[0])
            m_inst, _, _ = train_standard_classifier(m_inst, tr_l0, va_l0, 10, epochs=10, lr=2.0e-3, weight_decay=1e-4, device=device)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(m_inst.cpu().state_dict(), ckpt_p)
            m_inst.to(device)
        loaded_models[m_key] = m_inst

    flight_m = loaded_models["FLIGHT"]
    fc_data = build_grounded_flycomp_benchmark(seed=2027)
    v_sz8 = int(fc_data["vocab_size"])

    fc_ckpt_p = ckpt_dir / "e5_seed0_FLIGHT.pt"
    flight_fc_m = FLIGHTNetwork(
        anat_sub, optic=optic, mode="sequence",
        seq_input_dim=int(fc_data["seq_input_dim"]), num_classes=v_sz8, init_seed=SEEDS[0],
    ).to(device)
    if fc_ckpt_p.exists():
        flight_fc_m.load_state_dict(torch.load(fc_ckpt_p, map_location=device, weights_only=True))
    else:
        check_time_budget()
        set_global_seed(SEEDS[0])
        _ = _train_flycomp_model(flight_fc_m, fc_data, epochs=36, lr=3.0e-3, device=device)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(flight_fc_m.cpu().state_dict(), fc_ckpt_p)
        flight_fc_m.to(device)

    # 8B. Virtual Neurogenetics In-Silico Lesion Suite (Double Dissociation: Innate Vision vs. Delayed Associative Memory)
    lesions = {
        "Intact_FLIGHT": LesionConfig(),
        "Silence_GABAergic_APL": LesionConfig(silence_apl=True),
        "Silence_Dopaminergic_DAN": LesionConfig(silence_dan=True),
        "Ablate_50pct_KenyonCells_MB": LesionConfig(ablate_kc_fraction=0.50, seed=11),
        "Ablate_100pct_KenyonCells_MB": LesionConfig(ablate_kc_fraction=1.00, seed=11),
        "Lesion_50pct_CentralComplex": LesionConfig(ablate_cx_fraction=0.50, seed=22),
        "Lesion_100pct_CentralComplex": LesionConfig(ablate_cx_fraction=1.00, seed=22),
    }
    lesion_results = cache_get(cache_dir, "e8b_v2_lesions")
    if lesion_results is None:
        check_time_budget()
        lesion_results = {}
        bos_id = int(fc_data["bos_id"])
        for l_name, l_cfg in lesions.items():
            m_clean, _ = evaluate_classifier(flight_m, te_loader, 10, device, lesion=l_cfg)

            class _LesionWrapped(nn.Module):
                def __init__(self, inner: FLIGHTNetwork, lc: LesionConfig) -> None:
                    super().__init__()
                    self.inner = inner
                    self.lc = lc
                def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
                    return self.inner(x, lesion=self.lc, return_sequence=return_sequence)

            c_dict = evaluate_cifar10c_suite(_LesionWrapped(flight_m, l_cfg), raw_te_01[:500], raw_te_y[:500], device)
            c_mean = float(np.mean([np.mean(v) for v in c_dict.values()]))
            fc_les = evaluate_grounded_flycomp(
                _LesionWrapped(flight_fc_m, l_cfg), fc_data["test_groups"], fc_data["codebook"], device, bos_id=bos_id,
            )
            lesion_results[l_name] = {
                "clean_top1_acc": m_clean["top1_acc"],
                "corrupt_mean_acc": c_mean,
                "flycomp_4ineq_acc": float(fc_les["strict_4ineq_paired_acc"]),
            }
            print(
                f"  [E8B-Lesion] {l_name:30s} | Clean: {m_clean['top1_acc']:6.2f}% | "
                f"OOD: {c_mean:6.2f}% | FlyComp: {fc_les['strict_4ineq_paired_acc']:6.2f}%",
                flush=True,
            )
        cache_put(cache_dir, "e8b_v2_lesions", lesion_results)

    # 8C. Acute Post-Training Full-Pathway Random Neuron-Loss Fault-Tolerance Curve (0% -> 60% dropout, including VPN->LH)
    fault_tolerance = cache_get(cache_dir, "e8c_v2_fault_tolerance")
    if fault_tolerance is None:
        check_time_budget()
        drop_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
        fault_tolerance = {"FLIGHT": {}, "MaleCNS_Unsigned_RNN": {}, "ConnectomeX": {}}
        for dr in drop_rates:
            d_key = f"{int(dr*100)}pct"
            if dr == 0.0:
                m_c, _ = evaluate_classifier(flight_m, te_loader, 10, device)
                fault_tolerance["FLIGHT"][d_key] = m_c["top1_acc"]
            else:
                dr_accs = []
                for d_seed in (1, 2, 3):
                    mc, _ = evaluate_classifier(
                        flight_m, te_loader, 10, device,
                        lesion=LesionConfig(random_neuron_drop=dr, seed=d_seed * 17),
                    )
                    dr_accs.append(mc["top1_acc"])
                fault_tolerance["FLIGHT"][d_key] = float(np.mean(dr_accs))

            for b_key in ("MaleCNS_Unsigned_RNN", "ConnectomeX"):
                bm = loaded_models[b_key]
                bm.eval()
                if dr == 0.0:
                    mc, _ = evaluate_classifier(bm, te_loader, 10, device)
                    fault_tolerance[b_key][d_key] = mc["top1_acc"]
                else:
                    b_accs = []
                    for d_seed in (1, 2, 3):
                        rng = np.random.default_rng(d_seed * 17)
                        keep = (rng.random(bm.num_nodes) >= dr).astype(np.float32)
                        keep_t = torch.from_numpy(keep).to(device)
                        bm_copy = copy.deepcopy(bm)
                        with torch.no_grad():
                            if hasattr(bm_copy, "deg_norm"):
                                bm_copy.deg_norm.mul_(keep_t.unsqueeze(1))
                            elif hasattr(bm_copy, "norm_mask"):
                                bm_copy.norm_mask.mul_(keep_t.unsqueeze(1))
                        mc, _ = evaluate_classifier(bm_copy, te_loader, 10, device)
                        b_accs.append(mc["top1_acc"])
                    fault_tolerance[b_key][d_key] = float(np.mean(b_accs))
        cache_put(cache_dir, "e8c_v2_fault_tolerance", fault_tolerance)

    # 8D. Biophysical Hyperparameter Sensitivity Landscapes on Grounded-FlyComp
    kwta_grid = [0.04, 0.08, 0.12, 0.25, 0.50, 1.00]
    kwta_sweep = {}
    for kr in kwta_grid:
        k_str = f"{kr:.2f}"
        ckey = f"e8d_kwta_{k_str}"
        cached = cache_get(cache_dir, ckey)
        if cached is not None:
            kwta_sweep[k_str] = float(cached["acc"])
            continue
        check_time_budget()
        set_global_seed(42)
        enable_kw = kr < 0.99
        m_k = FLIGHTNetwork(
            anat_sub, optic=optic, mode="sequence",
            seq_input_dim=int(fc_data["seq_input_dim"]), num_classes=v_sz8,
            enable_apl_kwta=enable_kw, kwta_ratio=min(kr, 0.95), init_seed=42,
        )
        res_k = _train_flycomp_model(m_k, fc_data, epochs=flycomp_epochs, lr=3.0e-3, device=device)
        kwta_sweep[k_str] = float(res_k["strict_4ineq_paired_acc"])
        cache_put(cache_dir, ckey, {"acc": kwta_sweep[k_str]})

    ei_grid = [0.35, 0.72, 1.05, 1.50, 2.20]
    ei_sweep = {}
    for ei in ei_grid:
        e_str = f"{ei:.2f}"
        ckey = f"e8d_ei_{e_str}"
        cached = cache_get(cache_dir, ckey)
        if cached is not None:
            ei_sweep[e_str] = float(cached["acc"])
            continue
        check_time_budget()
        set_global_seed(42)
        m_e = FLIGHTNetwork(
            anat_sub, optic=optic, mode="sequence",
            seq_input_dim=int(fc_data["seq_input_dim"]), num_classes=v_sz8, init_seed=42,
        )
        with torch.no_grad():
            m_e.dscc.log_ei_gain.fill_(float(np.log(ei)))
        m_e.dscc.log_ei_gain.requires_grad_(False)
        res_e = _train_flycomp_model(m_e, fc_data, epochs=flycomp_epochs, lr=3.0e-3, device=device)
        ei_sweep[e_str] = float(res_e["strict_4ineq_paired_acc"])
        cache_put(cache_dir, ckey, {"acc": ei_sweep[e_str]})

    # 8E. Emergent Neuropil Functional Specialization & CKA Representational Similarity Matrix
    flight_m.eval()
    ol_acts, cx_acts, mb_acts, out_acts, mbon_acts = [], [], [], [], []
    with torch.no_grad():
        for xb, _ in te_loader:
            _, diag = flight_m(xb.to(device), return_diagnostics=True)
            ol_acts.append(diag["ol_state"].cpu().numpy())
            cx_acts.append(diag["cx_state"].cpu().numpy())
            mb_acts.append(diag["mb_state"].cpu().numpy())
            out_acts.append(diag["out_state"].cpu().numpy())
            mbon_acts.append(diag["mbon_act"].cpu().numpy())

    reps = {
        "Optic_VPN_Afferents": np.concatenate(ol_acts, axis=0),
        "Central_Complex": np.concatenate(cx_acts, axis=0),
        "Mushroom_Body_KC": np.concatenate(mb_acts, axis=0),
        "Descending_Out": np.concatenate(out_acts, axis=0),
        "MBON_Readout": np.concatenate(mbon_acts, axis=0),
    }
    rep_names = list(reps.keys())
    cka_matrix = np.zeros((len(rep_names), len(rep_names)), dtype=np.float64)
    for i, ni in enumerate(rep_names):
        for j, nj in enumerate(rep_names):
            cka_matrix[i, j] = linear_cka(reps[ni], reps[nj])

    learned_alpha = flight_m.hmtd.get_alpha().detach().cpu().numpy()
    comp_np = anat_sub.compartment_ids.numpy()
    learned_timescales = {
        "Optic_Lobe_alpha_mean": float(learned_alpha[comp_np == 0].mean()),
        "Central_Complex_alpha_mean": float(learned_alpha[comp_np == 1].mean()),
        "Mushroom_Body_alpha_mean": float(learned_alpha[comp_np == 2].mean()),
        "Descending_Out_alpha_mean": float(learned_alpha[comp_np == 3].mean()),
    }

    payload = {
        "experiment_id": "E8_Spectral_Theory_Virtual_Lesions_and_Representational_Geometry",
        "eval_type": "mixed_real_gt_and_structural_diagnostics",
        "spectral_and_transient_amplification": {
            "FLIGHT_dale_heterogeneous": spec_anat_dale,
            "FLIGHT_dale_homogeneous": spec_anat_hom,
            "Anatomical_unsigned_homogeneous": spec_anat_unsigned,
            "Sign_shuffled_heterogeneous": spec_sign_shuf,
            "Erdos_Renyi_heterogeneous": spec_er,
            "Degree_preserving_20_rewires": rewire_spec_agg,
        },
        "virtual_neurogenetics_lesions": lesion_results,
        "random_neuron_loss_fault_tolerance": fault_tolerance,
        "hyperparameter_sensitivity": {
            "kenyon_cell_kwta_sparsity_ratio_flycomp_acc": kwta_sweep,
            "ei_balance_ratio_flycomp_acc": ei_sweep,
        },
        "compartment_cka_similarity": {
            "compartments": rep_names,
            "matrix": cka_matrix.tolist(),
        },
        "learned_compartment_leak_alphas": learned_timescales,
    }
    atomic_write_json(res_dir / "e8_theory_lesions_diagnostics.json", payload)


def main() -> None:
    global _DEADLINE
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=str, default="all", help="Comma-separated suites: all, e12, e3, e4, e5, e6, e7, e8")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vision-train-size", type=int, default=5000)
    parser.add_argument("--vision-epochs", type=int, default=10)
    parser.add_argument("--time-budget", type=float, default=380.0, help="Graceful checkpoint exit time budget in seconds (<600s)")
    parser.add_argument("--reverse", action="store_true", help="Iterate E7 ablations in reverse order for bidirectional 2-worker execution")
    args = parser.parse_args()

    if args.time_budget > 0:
        _DEADLINE = time.perf_counter() + float(args.time_budget)

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    connectome_dir = ROOT / "data" / "connectome"
    data_root = ROOT / "data" / "datasets"
    res_dir = ROOT / "results"
    cache_dir = res_dir / ".cache"
    ckpt_dir = res_dir / "checkpoints"
    res_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    optic, _, anat_sub, er_sub, sign_shuf_sub, rewire_subs = build_substrates(connectome_dir)
    suites = {s.strip().lower() for s in args.suite.split(",")}
    run_all = "all" in suites

    if run_all or "e5" in suites:
        run_e5_grounded_reasoning(optic, anat_sub, er_sub, sign_shuf_sub, rewire_subs, res_dir, cache_dir, device)
    if run_all or "e12" in suites:
        run_e1_and_e2_vision_and_ood(
            optic, anat_sub, er_sub, sign_shuf_sub, rewire_subs, data_root, res_dir, cache_dir, ckpt_dir, device,
            train_subset_size=args.vision_train_size, epochs=args.vision_epochs,
        )
    if run_all or "e3" in suites:
        run_e3_biomedical(optic, anat_sub, er_sub, sign_shuf_sub, rewire_subs, data_root, res_dir, cache_dir, device, epochs=8)
    if run_all or "e4" in suites:
        run_e4_temporal_streams(optic, anat_sub, er_sub, sign_shuf_sub, rewire_subs, data_root, res_dir, cache_dir, device, epochs=12)
    if run_all or "e6" in suites:
        run_e6_continual_learning(optic, anat_sub, er_sub, sign_shuf_sub, rewire_subs, data_root, res_dir, cache_dir, device, epochs_per_task=5)
    if run_all or "e7" in suites:
        run_e7_ablations(
            optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub, data_root, res_dir, cache_dir, device,
            train_subset_size=args.vision_train_size, epochs_vision=args.vision_epochs, reverse=args.reverse,
        )
    if run_all or "e8" in suites:
        run_e8_theory_lesions_and_diagnostics(
            optic, anat_sub, er_sub, sign_shuf_sub, rewire_subs, data_root, res_dir, cache_dir, ckpt_dir, device,
            train_subset_size=args.vision_train_size,
        )

    print("\n[ALL_REQUESTED_SUITES_100PCT_COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
