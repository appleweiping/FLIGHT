"""Module 1: DSCC — Dale-Signed Synaptic Conductance Compiler & Spectral Theory.

Compiles an empirical connectome graph (synapse counts, neurotransmitter polarity,
and glutamatergic shunting masks) into differentiable, homeostatically balanced,
sign-constrained recurrent & retinotopic conductance operators.

Provides theoretical diagnostics validating:
- Proposition 3.1: Sign-Gauge Symmetry Breaking under Non-Negative Presynaptic Rates
- Proposition 3.2: Non-Normal Balanced Transient Amplification (Henrici Departure &
  Maximum Transient Energy Gain sup_{t>=0} ||exp(J t)||_2^2) across Anatomical vs.
  Degree-Preserving Rewired vs. Sign-Shuffled Connectomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ConnectomeSubstrate:
    """Tensorized connectome substrate ready for FLIGHT or null-control instantiation."""

    name: str
    binary_adj: torch.Tensor            # [N, N] float32 directed mask (post <- pre)
    synapse_prior: torch.Tensor         # [N, N] float32 log-normalized empirical synapse prior
    dale_signs: torch.Tensor            # [N] float32 (+1 ACh excitatory, -1 GABA/Glut inhibitory)
    is_glutamatergic: torch.Tensor      # [N] bool mask for divisive shunting channels
    is_dopaminergic: torch.Tensor       # [N] bool mask for PAM/PPL1 neuromodulatory channels
    compartment_ids: torch.Tensor       # [N] int64 (0=OL, 1=CX/CB, 2=MB, 3=Out)


def build_substrate_from_connectome(
    name: str,
    binary_adj: np.ndarray,
    synapse_adj: np.ndarray,
    dale_signs: np.ndarray,
    is_glutamatergic: np.ndarray,
    is_dopaminergic: np.ndarray,
    compartment_ids: np.ndarray,
    use_synapse_prior: bool = True,
) -> ConnectomeSubstrate:
    """Construct a proximal/distal dendritically normalized ConnectomeSubstrate.

    Separately normalizes proximal inter-compartment afferent arbors (c_pre != c_post)
    and distal intra-compartment recurrent arbors (c_pre == c_post), preventing rich
    biological intra-neuropil recurrence (in CX and MB) from artificially attenuating
    feedforward Calyx/VPN sensory drive.
    """
    mask = (binary_adj > 0).astype(np.float32)
    if use_synapse_prior:
        raw_p = (np.maximum(synapse_adj, 0.0) ** 0.45) * mask
    else:
        raw_p = mask.copy()

    same_comp = (compartment_ids[:, None] == compartment_ids[None, :]).astype(np.float32)
    diff_comp = 1.0 - same_comp

    p_inter = raw_p * diff_comp
    p_intra = raw_p * same_comp

    l2_inter = np.sqrt((p_inter ** 2).sum(axis=1, keepdims=True))
    l2_inter = np.where(l2_inter > 1e-6, l2_inter, 1.0)
    l2_intra = np.sqrt((p_intra ** 2).sum(axis=1, keepdims=True))
    l2_intra = np.where(l2_intra > 1e-6, l2_intra, 1.0)

    prior = (0.85 * (p_inter / l2_inter) + 0.55 * (p_intra / l2_intra)) * mask

    return ConnectomeSubstrate(
        name=name,
        binary_adj=torch.from_numpy(mask),
        synapse_prior=torch.from_numpy(prior.astype(np.float32)),
        dale_signs=torch.from_numpy(dale_signs.astype(np.float32)),
        is_glutamatergic=torch.from_numpy(is_glutamatergic.astype(bool)),
        is_dopaminergic=torch.from_numpy(is_dopaminergic.astype(bool)),
        compartment_ids=torch.from_numpy(compartment_ids.astype(np.int64)),
    )


class DaleSignedConductanceCompiler(nn.Module):
    """DSCC: Compiles anatomical masks & neurotransmitter signs into sign-definite E/I & shunting conductances.

    When `enforce_dale=True` (default in FLIGHT):
      W_{ij} = g_0 * M_{ij} * P_{ij} * s_j * g_post(i) * g_pre(j) * (1 + 0.20 * tanh(theta_{ij})) * gamma_EI(s_j)
    where s_j in {+1, -1} is neuron j's empirical neurotransmitter polarity (ACh vs GABA/Glut),
    P_{ij} is the postsynaptic-L2-normalized power-law synapse conductance prior, g_pre/g_post
    in (0.80, 1.20) are bounded cell-type release/dendritic gains, and presynaptic firing rates
    r_j = phi_+(v_j) >= 0 are strictly non-negative so Dale's Law breaks sign-gauge symmetry.

    When `enforce_dale=False` (Unsigned Connectome ablation / Cho et al. 2026 baseline mode):
      W_{ij} = (1 / sqrt(max(d_in(i), 1))) * M_{ij} * theta_{ij}, with G_shunt(h) = 1.
    """

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        enforce_dale: bool = True,
        enable_shunting: bool = True,
        ei_balance_init: float = 0.72,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_nodes = int(substrate.binary_adj.shape[0])
        self.enforce_dale = enforce_dale
        self.enable_shunting = enable_shunting and enforce_dale

        self.register_buffer("mask", substrate.binary_adj.clone())
        self.register_buffer("syn_prior", substrate.synapse_prior.clone())
        self.register_buffer("dale_signs", substrate.dale_signs.clone())
        self.register_buffer("glut_mask", substrate.is_glutamatergic.float())

        in_deg = torch.clamp(self.mask.sum(dim=1, keepdim=True), min=1.0)
        self.register_buffer("deg_norm", torch.rsqrt(in_deg))

        edge_post, edge_pre = torch.nonzero(self.mask > 0, as_tuple=True)
        self.register_buffer("edge_post", edge_post)
        self.register_buffer("edge_pre", edge_pre)
        num_edges = int(edge_post.numel())

        self.base_coupling = 1.65

        gen = torch.Generator()
        gen.manual_seed(init_seed)
        if enforce_dale:
            init_theta = 0.15 * torch.randn(num_edges, generator=gen)
            self.pre_gain = nn.Parameter(torch.zeros(self.num_nodes, dtype=torch.float32))
            self.post_gain = nn.Parameter(torch.zeros(self.num_nodes, dtype=torch.float32))
        else:
            init_theta = torch.randn(num_edges, generator=gen)
            self.register_parameter("pre_gain", None)
            self.register_parameter("post_gain", None)

        self.theta = nn.Parameter(init_theta)
        self.log_ei_gain = nn.Parameter(torch.tensor(float(np.log(ei_balance_init)), dtype=torch.float32))
        self.logit_shunt_beta = nn.Parameter(torch.tensor(-1.386, dtype=torch.float32))  # sigmoid ~ 0.20

    @property
    def num_active_edges(self) -> int:
        return int(self.theta.numel())

    def compiled_weight_matrix(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Assemble the [N, N] effective signed recurrent matrix W_eff and optional shunting matrix W_shunt."""
        w = torch.zeros((self.num_nodes, self.num_nodes), dtype=self.theta.dtype, device=self.theta.device)
        if self.enforce_dale:
            syn_mod = 1.0 + 0.20 * torch.tanh(self.theta)
            g_pre = (0.80 + 0.40 * torch.sigmoid(self.pre_gain))[self.edge_pre]
            g_post = (0.80 + 0.40 * torch.sigmoid(self.post_gain))[self.edge_post]
            pre_signs = self.dale_signs[self.edge_pre]
            ei_gain = torch.clamp(torch.exp(self.log_ei_gain), 0.30, 2.5)
            col_scale = torch.where(pre_signs > 0, torch.ones_like(pre_signs), ei_gain)
            prior_vals = self.syn_prior[self.edge_post, self.edge_pre]
            pos_cond = (self.base_coupling * syn_mod) * prior_vals * g_post * g_pre
            vals = pos_cond * pre_signs * col_scale
            w.index_put_((self.edge_post, self.edge_pre), vals)

            if self.enable_shunting:
                w_shunt = torch.zeros_like(w)
                glut_vals = pos_cond * self.glut_mask[self.edge_pre]
                w_shunt.index_put_((self.edge_post, self.edge_pre), glut_vals)
                return w, w_shunt
            return w, None
        else:
            w.index_put_((self.edge_post, self.edge_pre), self.theta)
            w = w * self.deg_norm
            return w, None

    def apply_compiled(
        self,
        h: torch.Tensor,
        drive: torch.Tensor,
        w_eff: torch.Tensor,
        w_shunt: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
    ) -> torch.Tensor:
        r = F.relu(h) if self.enforce_dale else h
        syn_current = drive + F.linear(r, w_eff)
        if w_shunt is not None and beta is not None:
            denom = 1.0 + beta * F.linear(r, w_shunt)
            return syn_current / denom
        return syn_current

    def forward(self, h: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
        """Compute Dale-signed & divisively shunted postsynaptic pre-activation current."""
        w_eff, w_shunt = self.compiled_weight_matrix()
        beta = (0.5 * torch.sigmoid(self.logit_shunt_beta)) if w_shunt is not None else None
        return self.apply_compiled(h, drive, w_eff, w_shunt, beta)


def analyze_jacobian_and_amplification(
    w_eff: np.ndarray,
    alpha_vec: np.ndarray,
    time_grid: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Empirical spectral & non-normal transient amplification analyzer (Propositions 3.1 & 3.2).

    Continuous-time linearized Jacobian around resting equilibrium:
        J = diag(alpha) @ (-I + W_eff)
    Computes:
      - spectral_abscissa: max_k Re(lambda_k(J)) (stability requires < 0)
      - spectral_radius_W: max_k |lambda_k(W_eff)|
      - henrici_non_normality: sqrt(||J||_F^2 - sum_k |lambda_k(J)|^2) / ||J||_F
      - numerical_abscissa: max_k lambda_k((J + J^T)/2) (initial transient growth rate > 0 => non-normal amplification!)
      - max_transient_gain: max_{t in time_grid} ||exp(J * t)||_2^2
    """
    n = w_eff.shape[0]
    a_diag = np.diag(alpha_vec.astype(np.float64))
    w64 = w_eff.astype(np.float64)
    j_mat = a_diag @ (-np.eye(n, dtype=np.float64) + w64)

    eig_w = scipy.linalg.eigvals(w64)
    eig_j = scipy.linalg.eigvals(j_mat)

    spec_radius_w = float(np.max(np.abs(eig_w)))
    spec_abscissa_j = float(np.max(np.real(eig_j)))

    frob_sq = float(np.sum(j_mat ** 2))
    eig_sq = float(np.sum(np.abs(eig_j) ** 2))
    henrici = float(np.sqrt(max(frob_sq - eig_sq, 0.0)) / max(np.sqrt(frob_sq), 1e-8))

    sym_j = 0.5 * (j_mat + j_mat.T)
    num_abscissa = float(np.max(scipy.linalg.eigvalsh(sym_j)))

    # Stabilize J uniformly if abscissa >= -0.02 so transient envelope is measured at matched stability margin
    margin_shift = max(spec_abscissa_j + 0.05, 0.0)
    j_stable = j_mat - margin_shift * np.eye(n, dtype=np.float64)

    if time_grid is None:
        time_grid = np.linspace(0.0, 12.0, 25)

    gains = []
    for t in time_grid:
        expm_jt = scipy.linalg.expm(j_stable * float(t))
        s_max = scipy.linalg.svdvals(expm_jt)[0]
        gains.append(float(s_max ** 2))

    return {
        "spectral_radius_W": spec_radius_w,
        "spectral_abscissa_J": spec_abscissa_j,
        "henrici_non_normality": henrici,
        "numerical_abscissa": num_abscissa,
        "max_transient_energy_gain": float(max(gains)),
        "peak_transient_time": float(time_grid[int(np.argmax(gains))]),
    }
