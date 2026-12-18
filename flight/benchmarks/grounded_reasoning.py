"""Benchmark 5: Grounded Relational Compositional Reasoning & Bounded Carry Arithmetic.

Implements the direct head-to-head cognitive & compositional generalization protocols
introduced by Cho, Kang & Kim (KAIST, arXiv:2610.10014, Oct 2026):

1. `Bounded-Addition` (a + b <= 100):
   - All 5,151 ordered pairs (a, b) with a, b >= 0 and a + b <= 100.
   - Commuted unordered pairs {a, b} are grouped BEFORE splitting (3,584 train /
     775 val / 792 test) so zero operand-pair leakage occurs across splits.
   - Evaluates Overall Held-Out Exact Accuracy (%), Carry-Stratified Accuracy
     (a%10 + b%10 >= 10, a+b < 100), No-Carry Accuracy, and MAE.

2. `Grounded-FlyComp` (Strict 4-Inequality Paired Scene-Reversal & Counterfactual Grounding):
   - 24 mechanosensory/gustatory leg channels (6 legs x 4 modalities: touch, taste,
     movement, pressure) with binary (strength, duration, speed) waveform envelopes
     over 16 sensory encoding steps + orthonormal 64-dim symbol sequence encoding
     for rendered controlled English descriptions.
   - All 276 unordered channel pairs {c1, c2} partitioned strictly into:
     228 train pairs, 24 cyclic-adjacent composition-val pairs {i, (i+1)%24},
     and 24 offset-5 composition-test pairs {i, (i+5)%24}.
   - Primary Endpoint: Strict 4-Inequality Paired Group Accuracy across 192 held-out
     composition-test groups (analytic chance = 4 / 4! = 1/6 = 16.67%):
       s(r, y) > s(r, y_rev)  AND  s(r_rev, y_rev) > s(r_rev, y)
       AND s(r, y) > s(r_rev, y)  AND  s(r_rev, y_rev) > s(r, y_rev).
   - Interventions: Deterministic 48-group Sensory-Shuffle Drop & Pair-Preserving
     Counterfactual Attribute Sensitivity (strength, duration, speed, order).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# Part A: Bounded Carry-Stratified Addition (a + b <= 100)
# ==============================================================================

def _encode_addition_pair(a: int, b: int) -> np.ndarray:
    """47-channel structured digit + place encoding matching Cho et al. (2026) §3.3."""
    vec = np.zeros(47, dtype=np.float32)

    def _enc_num(n: int) -> np.ndarray:
        sub = np.zeros(22, dtype=np.float32)
        hundreds = 1 if n == 100 else 0
        tens = (n // 10) % 10
        ones = n % 10
        sub[tens] = 1.0                 # 0..9 one-hot tens
        sub[10 + ones] = 1.0            # 10..19 one-hot ones
        sub[20] = float(hundreds)       # 100s indicator
        sub[21] = float(n) / 100.0      # Continuous magnitude analog afferent
        return sub

    vec[0:22] = _enc_num(a)
    vec[22:44] = _enc_num(b)
    vec[44] = 1.0  # '+' operator channel
    vec[45] = 1.0 if (a >= 10) else 0.0
    vec[46] = 1.0 if (b >= 10) else 0.0
    return vec


def build_bounded_addition_splits(seed: int = 2026) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
    """Create strict commuted-pair-disjoint train (3,584) / val (775) / test (792) splits."""
    pair_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for a in range(101):
        for b in range(101 - a):
            key = (min(a, b), max(a, b))
            pair_groups.setdefault(key, []).append((a, b))

    keys = sorted(pair_groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)

    train_pairs, val_pairs, test_pairs = [], [], []
    for k in keys:
        grp = pair_groups[k]
        if len(train_pairs) + len(grp) <= 3584:
            train_pairs.extend(grp)
        elif len(val_pairs) + len(grp) <= 775:
            val_pairs.extend(grp)
        else:
            test_pairs.extend(grp)

    # Verify zero unordered operand-pair leakage across splits
    tr_set = {(min(a, b), max(a, b)) for a, b in train_pairs}
    va_set = {(min(a, b), max(a, b)) for a, b in val_pairs}
    te_set = {(min(a, b), max(a, b)) for a, b in test_pairs}
    assert tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)

    out = {}
    for split_name, plist in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        xs = np.stack([_encode_addition_pair(a, b) for a, b in plist], axis=0)
        ys = np.array([a + b for a, b in plist], dtype=np.int64)
        ab = np.array(plist, dtype=np.int64)
        # Repeat static drive over T=6 temporal integration steps: [N, 6, 47]
        x_seq = np.repeat(xs[:, None, :], repeats=6, axis=1)
        out[split_name] = (torch.from_numpy(x_seq), torch.from_numpy(ys), ab)
    return out


def addition_loss_with_ordinal_cdf(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy + ordinal CDF regularizer (sharpening exact integer hits while penalizing large MAE)."""
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=-1)
    pred_cdf = torch.cumsum(probs, dim=-1)[:, :-1]  # [B, 100]
    grid = torch.arange(100, device=targets.device).unsqueeze(0)
    true_cdf = (targets.unsqueeze(1) <= grid).to(probs.dtype)
    cdf_loss = ((pred_cdf - true_cdf) ** 2).mean()
    return ce + 0.25 * cdf_loss


@torch.no_grad()
def evaluate_bounded_addition(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    ab_test: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate exact held-out accuracy, carry-stratified accuracy (<100), no-carry accuracy, and MAE."""
    model.eval()
    logits = model(x_test.to(device)).cpu().numpy()
    preds = logits.argmax(axis=-1)
    y_np = y_test.numpy()

    correct = (preds == y_np).astype(np.float64)
    overall_acc = float(correct.mean() * 100.0)
    mae = float(np.abs(preds - y_np).mean())

    a = ab_test[:, 0]
    b = ab_test[:, 1]
    under_100 = (a + b) < 100
    has_carry = ((a % 10) + (b % 10)) >= 10

    carry_mask = under_100 & has_carry
    nocarry_mask = under_100 & (~has_carry)

    carry_acc = float(correct[carry_mask].mean() * 100.0) if carry_mask.any() else float("nan")
    nocarry_acc = float(correct[nocarry_mask].mean() * 100.0) if nocarry_mask.any() else float("nan")

    return {
        "overall_exact_acc": overall_acc,
        "carry_under100_acc": carry_acc,
        "nocarry_under100_acc": nocarry_acc,
        "mae": mae,
        "num_test_examples": int(len(y_np)),
        "num_carry_examples": int(carry_mask.sum()),
    }


# ==============================================================================
# Part B: Grounded Relational Compositional Language (`Grounded-FlyComp`)
# ==============================================================================

LEG_NAMES = [
    "left front leg",
    "left middle leg",
    "left hind leg",
    "right front leg",
    "right middle leg",
    "right hind leg",
]
SIGNAL_KINDS = ["touch", "taste", "movement", "pressure"]


@dataclass
class FlyEvent:
    leg: int       # 0..5
    kind: int      # 0..3
    strength: int  # 0=weak, 1=strong
    duration: int  # 0=short, 1=long
    speed: int     # 0=slow, 1=fast

    @property
    def channel(self) -> int:
        return 4 * self.leg + self.kind


def _build_vocabulary_and_codebook(code_dim: int = 32, seed: int = 2026) -> Tuple[Dict[str, int], np.ndarray]:
    words = [
        "<pad>", "<bos>", "<eos>", "<sep>", "the", "weak", "strong", "touch", "taste",
        "movement", "pressure", "on", "left", "right", "front", "middle", "hind", "leg",
        "happened", "before", "after", "first", "last", "signal", "started", "slowly",
        "quickly", "and", "stopped", "a", "short", "long", "time", ".",
    ]
    vocab = {w: i for i, w in enumerate(words)}
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((max(code_dim, len(words)), len(words)))
    q, _ = np.linalg.qr(mat)
    codebook = q[:code_dim, : len(words)].T.astype(np.float32)  # [V, code_dim] orthonormal columns
    return vocab, codebook


def _encode_sensory_waveform(e1: FlyEvent, e2: FlyEvent, rng: np.random.Generator) -> np.ndarray:
    """Encode two 4-step sensory events into [8, 24] mechanosensory/gustatory amplitude stream."""
    stream = np.zeros((8, 24), dtype=np.float32)
    for idx, ev in enumerate([e1, e2]):
        t0 = idx * 4
        dur_steps = 4 if ev.duration == 1 else 2
        base_amp = 0.90 if ev.strength == 1 else 0.35
        for dt in range(dur_steps):
            env = 1.0 if ev.speed == 1 else (0.45 + 0.55 * (dt / max(dur_steps - 1, 1)))
            noise = float(rng.normal(0.0, 0.003))
            stream[t0 + dt, ev.channel] = float(np.clip(base_amp * env + noise, 0.0, 1.0))
    return stream


def _render_description_tokens(e1: FlyEvent, e2: FlyEvent, vocab: Dict[str, int]) -> List[int]:
    """Render fixed-length 14-token content-dense relation-first description (zero filler dilution)."""
    s1 = "strong" if e1.strength == 1 else "weak"
    s2 = "strong" if e2.strength == 1 else "weak"
    k1 = SIGNAL_KINDS[e1.kind]
    k2 = SIGNAL_KINDS[e2.kind]
    l1_side, l1_pos, _ = LEG_NAMES[e1.leg].split()
    l2_side, l2_pos, _ = LEG_NAMES[e2.leg].split()
    sp1 = "quickly" if e1.speed == 1 else "slowly"
    sp2 = "quickly" if e2.speed == 1 else "slowly"
    du1 = "long" if e1.duration == 1 else "short"
    du2 = "long" if e2.duration == 1 else "short"

    words = [
        s1, k1, l1_side, l1_pos, sp1, du1,
        "before",
        s2, k2, l2_side, l2_pos, sp2, du2,
        "<eos>",
    ]
    return [vocab[w] for w in words]


def _compose_teacher_forced_sequence(
    sensory_8x24: np.ndarray,
    target_tokens: List[int],
    bos_id: int,
    codebook: np.ndarray,
    delay_steps: int = 8,
) -> np.ndarray:
    """Pack 8-step sensory phase + 8-step working-memory maintenance delay + 14-step teacher-forced input into [30, 24 + code_dim]."""
    v_dim = codebook.shape[1]
    t_tok = len(target_tokens)
    prefix = 8 + delay_steps
    total_t = prefix + t_tok
    seq = np.zeros((total_t, 24 + v_dim), dtype=np.float32)
    seq[:8, :24] = sensory_8x24
    in_toks = [bos_id] + list(target_tokens[:-1])
    seq[prefix:, 24:] = codebook[np.asarray(in_toks, dtype=np.int64)]
    return seq


def build_grounded_flycomp_benchmark(seed: int = 2027) -> Dict[str, object]:
    """Construct strict channel-pair-disjoint Grounded-FlyComp teacher-forced corpus & 4-inequality test groups.

    All 276 unordered channel pairs {c1, c2} are partitioned into:
      - 24 composition-val pairs:  {i, (i + 1) mod 24}
      - 24 composition-test pairs: {i, (i + 5) mod 24}
      - 228 training pairs:        all remaining unordered pairs
    """
    vocab, codebook = _build_vocabulary_and_codebook(code_dim=32, seed=seed)
    bos_id = vocab["<bos>"]
    val_pairs = {(min(i, (i + 1) % 24), max(i, (i + 1) % 24)) for i in range(24)}
    test_pairs = {(min(i, (i + 5) % 24), max(i, (i + 5) % 24)) for i in range(24)}
    all_pairs = {(i, j) for i in range(24) for j in range(i + 1, 24)}
    train_pairs = sorted(all_pairs - val_pairs - test_pairs)
    val_pairs_list = sorted(val_pairs)
    test_pairs_list = sorted(test_pairs)

    assert len(train_pairs) == 228 and len(val_pairs_list) == 24 and len(test_pairs_list) == 24

    def _event_from_channel(ch: int, rng: np.random.Generator) -> FlyEvent:
        return FlyEvent(
            leg=ch // 4,
            kind=ch % 4,
            strength=int(rng.integers(0, 2)),
            duration=int(rng.integers(0, 2)),
            speed=int(rng.integers(0, 2)),
        )

    rng = np.random.default_rng(seed)

    tr_x, tr_y = [], []
    for c1, c2 in train_pairs:
        for _ in range(10):
            a_ch, b_ch = (c1, c2) if rng.random() < 0.5 else (c2, c1)
            e1 = _event_from_channel(a_ch, rng)
            e2 = _event_from_channel(b_ch, rng)
            sens = _encode_sensory_waveform(e1, e2, rng)
            toks = _render_description_tokens(e1, e2, vocab)
            tr_x.append(_compose_teacher_forced_sequence(sens, toks, bos_id, codebook))
            tr_y.append(toks)

    def _build_eval_groups(pair_list: List[Tuple[int, int]], groups_per_pair: int, g_seed: int):
        g_rng = np.random.default_rng(g_seed)
        groups = []
        for p_idx, (c1, c2) in enumerate(pair_list):
            for g in range(groups_per_pair):
                a_ch, b_ch = (c1, c2) if (g % 2 == 0) else (c2, c1)
                e1 = _event_from_channel(a_ch, g_rng)
                e2 = _event_from_channel(b_ch, g_rng)
                sens_orig = _encode_sensory_waveform(e1, e2, g_rng)
                sens_rev = _encode_sensory_waveform(e2, e1, g_rng)
                tok_orig = _render_description_tokens(e1, e2, vocab)
                tok_rev = _render_description_tokens(e2, e1, vocab)

                cfs = {}
                for factor in ("strength", "duration", "speed"):
                    e1_c = FlyEvent(
                        e1.leg,
                        e1.kind,
                        1 - e1.strength if factor == "strength" else e1.strength,
                        1 - e1.duration if factor == "duration" else e1.duration,
                        1 - e1.speed if factor == "speed" else e1.speed,
                    )
                    cfs[factor] = (
                        _encode_sensory_waveform(e1_c, e2, g_rng),
                        _render_description_tokens(e1_c, e2, vocab),
                    )

                groups.append({
                    "pair_family": p_idx,
                    "group_idx_in_family": g,
                    "sens_orig": sens_orig,
                    "sens_rev": sens_rev,
                    "tok_orig": tok_orig,
                    "tok_rev": tok_rev,
                    "counterfactuals": cfs,
                })
        return groups

    val_groups = _build_eval_groups(val_pairs_list, groups_per_pair=4, g_seed=seed + 11)
    test_groups = _build_eval_groups(test_pairs_list, groups_per_pair=8, g_seed=seed + 29)

    train_x_t = torch.from_numpy(np.stack(tr_x, axis=0))
    train_y_t = torch.from_numpy(np.asarray(tr_y, dtype=np.int64))

    return {
        "train_dataset": TensorDataset(train_x_t, train_y_t),
        "val_groups": val_groups,
        "test_groups": test_groups,
        "codebook": codebook,
        "bos_id": bos_id,
        "vocab_size": int(codebook.shape[0]),
        "seq_input_dim": int(24 + codebook.shape[1]),
    }


@torch.no_grad()
def evaluate_grounded_flycomp(
    model: nn.Module,
    groups: List[Dict[str, object]],
    codebook: np.ndarray,
    device: torch.device,
    bos_id: int = 1,
    fast_val_only: bool = False,
) -> Dict[str, float]:
    """Evaluate Cho et al. (2026) Strict 4-Inequality Teacher-Forced Log-Prob Score, Shuffle & Counterfactuals."""
    model.eval()

    def _score_pairs(batch_seqs: List[np.ndarray], batch_targets: List[List[int]]) -> np.ndarray:
        x = torch.from_numpy(np.stack(batch_seqs, axis=0)).to(device)
        y = torch.from_numpy(np.asarray(batch_targets, dtype=np.int64)).to(device)  # [N, 14]
        out_chunks = []
        for s in range(0, len(x), 256):
            seq_logits = model(x[s : s + 256], return_sequence=True)  # [b, T, V]
            ans_logits = seq_logits[:, -y.shape[1] :, :]              # [b, 14, V]
            log_probs = F.log_softmax(ans_logits, dim=-1)
            tgt = y[s : s + 256].unsqueeze(-1)
            tok_lp = log_probs.gather(-1, tgt).squeeze(-1)            # [b, 14]
            out_chunks.append(tok_lp.sum(dim=-1).cpu().numpy())
        return np.concatenate(out_chunks, axis=0)

    # 1. Primary 4-Inequality Paired Scene-Reversal Endpoint across all groups
    quad_seqs, quad_tgts = [], []
    for grp in groups:
        s_r = grp["sens_orig"]
        s_rev = grp["sens_rev"]
        t_y = grp["tok_orig"]
        t_rev = grp["tok_rev"]
        quad_seqs.extend([
            _compose_teacher_forced_sequence(s_r, t_y, bos_id, codebook),
            _compose_teacher_forced_sequence(s_r, t_rev, bos_id, codebook),
            _compose_teacher_forced_sequence(s_rev, t_rev, bos_id, codebook),
            _compose_teacher_forced_sequence(s_rev, t_y, bos_id, codebook),
        ])
        quad_tgts.extend([t_y, t_rev, t_rev, t_y])

    all_scores = _score_pairs(quad_seqs, quad_tgts).reshape(len(groups), 4)
    s_ry, s_ryrev, s_rrevyrev, s_rrevy = (
        all_scores[:, 0],
        all_scores[:, 1],
        all_scores[:, 2],
        all_scores[:, 3],
    )
    strict_4ineq = (
        (s_ry > s_ryrev)
        & (s_rrevyrev > s_rrevy)
        & (s_ry > s_rrevy)
        & (s_rrevyrev > s_ryrev)
    )
    primary_score = float(strict_4ineq.mean() * 100.0)
    if fast_val_only:
        return {"strict_4ineq_paired_acc": primary_score}

    # 2. 48-Group Deterministic Sensory-Shuffle Causal Intervention
    inter_groups = [g for g in groups if int(g["group_idx_in_family"]) < 2]
    normal_seqs, normal_tgts, shuf_seqs, shuf_tgts = [], [], [], []
    m_int = len(inter_groups)
    for idx in range(m_int):
        g_curr = inter_groups[idx]
        g_next = inter_groups[(idx + 1) % m_int]
        for s_o, s_r, s_list, t_list in [
            (g_curr["sens_orig"], g_curr["sens_rev"], normal_seqs, normal_tgts),
            (g_next["sens_orig"], g_next["sens_rev"], shuf_seqs, shuf_tgts),
        ]:
            t_y, t_rev = g_curr["tok_orig"], g_curr["tok_rev"]
            s_list.extend([
                _compose_teacher_forced_sequence(s_o, t_y, bos_id, codebook),
                _compose_teacher_forced_sequence(s_o, t_rev, bos_id, codebook),
                _compose_teacher_forced_sequence(s_r, t_rev, bos_id, codebook),
                _compose_teacher_forced_sequence(s_r, t_y, bos_id, codebook),
            ])
            t_list.extend([t_y, t_rev, t_rev, t_y])

    norm_sc = _score_pairs(normal_seqs, normal_tgts).reshape(m_int, 4)
    shuf_sc = _score_pairs(shuf_seqs, shuf_tgts).reshape(m_int, 4)
    norm_ok = (norm_sc[:, 0] > norm_sc[:, 1]) & (norm_sc[:, 2] > norm_sc[:, 3]) & (norm_sc[:, 0] > norm_sc[:, 3]) & (norm_sc[:, 2] > norm_sc[:, 1])
    shuf_ok = (shuf_sc[:, 0] > shuf_sc[:, 1]) & (shuf_sc[:, 2] > shuf_sc[:, 3]) & (shuf_sc[:, 0] > shuf_sc[:, 3]) & (shuf_sc[:, 2] > shuf_sc[:, 1])
    inter_normal_pct = float(norm_ok.mean() * 100.0)
    inter_shuffled_pct = float(shuf_ok.mean() * 100.0)

    # 3. Pair-Preserving Counterfactual Attribute Sensitivity (strength, duration, speed, order)
    cf_scores: Dict[str, float] = {}
    for factor in ("strength", "duration", "speed"):
        cf_seqs, cf_tgts = [], []
        for g_curr in inter_groups:
            s_c, t_c = g_curr["counterfactuals"][factor]
            t_y = g_curr["tok_orig"]
            cf_seqs.extend([
                _compose_teacher_forced_sequence(g_curr["sens_orig"], t_y, bos_id, codebook),
                _compose_teacher_forced_sequence(g_curr["sens_orig"], t_c, bos_id, codebook),
                _compose_teacher_forced_sequence(s_c, t_c, bos_id, codebook),
                _compose_teacher_forced_sequence(s_c, t_y, bos_id, codebook),
            ])
            cf_tgts.extend([t_y, t_c, t_c, t_y])
        csc = _score_pairs(cf_seqs, cf_tgts).reshape(m_int, 4)
        two_pref = (csc[:, 0] > csc[:, 1]) & (csc[:, 2] > csc[:, 3])
        cf_scores[factor] = float(two_pref.mean() * 100.0)

    order_two_pref = (norm_sc[:, 0] > norm_sc[:, 1]) & (norm_sc[:, 2] > norm_sc[:, 3])
    cf_scores["order"] = float(order_two_pref.mean() * 100.0)
    cf_mean = float(np.mean(list(cf_scores.values())))

    return {
        "strict_4ineq_paired_acc": primary_score,
        "chance_reference_pct": 100.0 / 6.0,
        "intervention_48_normal_acc": inter_normal_pct,
        "intervention_48_sensory_shuffled_acc": inter_shuffled_pct,
        "sensory_shuffle_drop_pp": inter_normal_pct - inter_shuffled_pct,
        "counterfactual_mean_2pref_acc": cf_mean,
        "counterfactual_strength_acc": cf_scores["strength"],
        "counterfactual_duration_acc": cf_scores["duration"],
        "counterfactual_speed_acc": cf_scores["speed"],
        "counterfactual_order_acc": cf_scores["order"],
    }
