"""Unit and integrity test suite for FLIGHT modules, baselines, null models, and metrics."""

from __future__ import annotations

import numpy as np
import torch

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
from flight.benchmarks.grounded_reasoning import (
    build_bounded_addition_splits,
    build_grounded_flycomp_benchmark,
)
from flight.connectome.compiler import (
    DaleSignedConductanceCompiler,
    analyze_jacobian_and_amplification,
    build_substrate_from_connectome,
)
from flight.connectome.loader import OpticLobeConnectome
from flight.connectome.null_models import maslov_sneppen_directed_rewire, sign_shuffled_null
from flight.modules.dynamics import LesionConfig
from flight.modules.flight_net import FLIGHTNetwork


def _make_toy_connectome():
    rng = np.random.default_rng(123)
    n = 48
    bin_adj = (rng.random((n, n)) < 0.18).astype(np.float32)
    syn_adj = bin_adj * rng.integers(5, 80, size=(n, n)).astype(np.float32)
    dale = np.where(rng.random(n) < 0.72, 1.0, -1.0).astype(np.float32)
    is_glut = (dale < 0) & (rng.random(n) < 0.35)
    is_da = rng.random(n) < 0.08
    comp = np.array([0] * 12 + [1] * 16 + [2] * 12 + [3] * 8, dtype=np.int64)
    sub = build_substrate_from_connectome("toy", bin_adj, syn_adj, dale, is_glut, is_da, comp)

    n_ol = 16
    ol_syn = (rng.random((n_ol, n_ol)) < 0.25).astype(np.float32) * 20.0
    ol_sign = np.where(rng.random((n_ol, n_ol)) < 0.6, 1.0, -1.0).astype(np.float32)
    optic = OpticLobeConnectome(
        cell_types=[f"R{i}" for i in range(1, 5)] + [f"C{i}" for i in range(12)],
        synapse_matrix=ol_syn,
        polarity_vector=np.ones(n_ol, dtype=np.float32),
        edge_sign_matrix=ol_sign,
        center_matrix=ol_syn * 0.6,
        surround_matrix=ol_syn * 0.4,
        photoreceptor_indices=np.arange(4, dtype=np.int64),
        lamina_on_indices=np.arange(4, 8, dtype=np.int64),
        lamina_off_indices=np.arange(8, 12, dtype=np.int64),
        output_projection_indices=np.arange(12, 16, dtype=np.int64),
    )
    return sub, optic


def test_dale_polarity_and_rewiring_invariants() -> None:
    sub, _ = _make_toy_connectome()
    dscc = DaleSignedConductanceCompiler(sub, enforce_dale=True, enable_shunting=True)
    w_eff, w_shunt = dscc.compiled_weight_matrix()
    assert w_shunt is not None

    exc_cols = sub.dale_signs > 0
    inh_cols = sub.dale_signs < 0
    assert torch.all(w_eff[:, exc_cols] >= -1e-7)
    assert torch.all(w_eff[:, inh_cols] <= 1e-7)

    rewired, rewired_w, st = maslov_sneppen_directed_rewire(
        sub.binary_adj.numpy(), synapse_adj=sub.synapse_prior.numpy(), swaps_per_edge=5, seed=7
    )
    assert np.array_equal(rewired.sum(axis=0), sub.binary_adj.numpy().sum(axis=0))
    assert np.array_equal(rewired.sum(axis=1), sub.binary_adj.numpy().sum(axis=1))
    assert np.allclose(rewired_w.sum(axis=0), sub.synapse_prior.numpy().sum(axis=0), atol=1e-4)
    assert st["edge_overlap_fraction"] < 0.65

    shuf_dale = sign_shuffled_null(sub.dale_signs.numpy(), seed=9)
    assert int((shuf_dale > 0).sum()) == int((sub.dale_signs.numpy() > 0).sum())


def test_all_models_forward_backward_and_lesions() -> None:
    sub, optic = _make_toy_connectome()
    x_img = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])

    model = FLIGHTNetwork(sub, optic=optic, mode="vision", num_classes=5)
    assert model.count_trainable_parameters() > 0
    logits, diag = model(x_img, return_diagnostics=True)
    assert logits.shape == (4, 5)
    assert 0.0 <= float(diag["mb_sparsity"].item()) <= 1.0
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()

    # Verify targeted lesions and 100% full-pathway random neuron dropout (including VPN->LH)
    les = LesionConfig(silence_apl=True, ablate_kc_fraction=0.3, silence_dan=True)
    logits_les = model(x_img, lesion=les)
    assert logits_les.shape == (4, 5)

    _, diag_drop100 = model(x_img, lesion=LesionConfig(random_neuron_drop=1.0, seed=5), return_diagnostics=True)
    assert torch.allclose(diag_drop100["ol_eff"], torch.zeros_like(diag_drop100["ol_eff"]))

    for b_cls in [
        lambda: FlyVisDMNBaseline(optic, mode="vision", num_classes=5),
        lambda: ConnectomeXBaseline(sub, mode="vision", num_classes=5),
        lambda: MaleCNSUnsignedRNN(sub, mode="vision", num_classes=5),
        lambda: FlyGMGraphNet(sub, mode="vision", num_classes=5),
        lambda: CfCLiquidBaseline(mode="vision", num_classes=5),
        lambda: LIFSNNBaseline(mode="vision", num_classes=5),
        lambda: BioESNBaseline(sub, mode="vision", num_classes=5),
        lambda: ResNetCompactBaseline(mode="vision", num_classes=5),
        lambda: DeiTCompactBaseline(mode="vision", num_classes=5),
    ]:
        m = b_cls()
        out = m(x_img)
        assert out.shape == (4, 5)


def test_split_disjointness_metrics_and_spectral_analyzer() -> None:
    splits = build_bounded_addition_splits(seed=2026)
    assert len(splits["train"][1]) + len(splits["val"][1]) + len(splits["test"][1]) == 5151

    fc = build_grounded_flycomp_benchmark(seed=2027)
    assert len(fc["test_groups"]) == 192

    sub, _ = _make_toy_connectome()
    dscc = DaleSignedConductanceCompiler(sub, enforce_dale=True)
    w_np = dscc.compiled_weight_matrix()[0].detach().numpy()
    spec = analyze_jacobian_and_amplification(w_np, np.full(w_np.shape[0], 0.35))
    assert spec["max_transient_energy_gain"] >= 1.0

    rk = compute_finite_ensemble_rank_and_bootstrap(75.0, [50.0 + i for i in range(20)])
    assert rk["rank_position"] == "1/21"

    probs = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3], [0.3, 0.7]], dtype=np.float64)
    targets = np.array([0, 1, 0, 1], dtype=np.int64)
    cm = compute_classification_metrics(probs, targets, num_classes=2)
    assert cm["top1_acc"] == 100.0 and cm["macro_f1"] == 100.0 and cm["macro_auroc"] == 100.0

    cs = compute_corruption_summary(80.0, {"gaussian_noise": [60.0, 50.0, 40.0, 30.0, 20.0]}, {"gaussian_noise": 60.0})
    assert abs(cs["mean_corrupt_acc"] - 40.0) < 1e-6 and abs(cs["normalized_mce"] - 100.0) < 1e-6

    acc_mat = np.array([[80.0, 0.0], [60.0, 70.0]], dtype=np.float64)
    clm = compute_continual_metrics(acc_mat)
    assert abs(clm["final_average_acc"] - 65.0) < 1e-6 and abs(clm["average_forgetting"] - 20.0) < 1e-6

    x_rep = np.eye(8, dtype=np.float64)
    assert abs(linear_cka(x_rep, x_rep * 2.0) - 1.0) < 1e-6
    ss = summarize_seeds([10.0, 20.0, 30.0])
    assert ss["mean"] == 20.0 and ss["n_seeds"] == 3


if __name__ == "__main__":
    test_dale_polarity_and_rewiring_invariants()
    test_all_models_forward_backward_and_lesions()
    test_split_disjointness_metrics_and_spectral_analyzer()
    print("ALL_FLIGHT_UNIT_TESTS_PASSED")
