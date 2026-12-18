"""Module 3: DTEP — Dopaminergic Three-Factor Eligibility Plasticity.

Models the PAM/PPL1 Dopaminergic Neuron (DAN) modulation of Mushroom Body
Kenyon-Cell -> MBON compartments (Aso et al., eLife 2014; Fremaux & Gerstner, 2016):
  1. Fast Three-Factor Eligibility Modulation:
     Computes presynaptic KC x postsynaptic MBON local eligibility traces gated by a
     DAN surprise/confidence third factor delta_DA(x), enabling single-pass test-time
     recalibration under severe OOD sensory corruptions (CIFAR-10-C).
  2. Dopaminergic Synaptic Consolidation & Orthogonal KC Subspace Gating:
     Tracks cumulative dopaminergic eligibility importance Omega_{m,k} across tasks
     to protect consolidated KC->MBON synapses during replay-free continual learning.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DopaminergicEligibilityPlasticity(nn.Module):
    """DTEP: Three-factor KC->MBON compartmental readout with DAN surprise gating & consolidation."""

    def __init__(
        self,
        ol_dim: int,
        kc_dim: int,
        cx_dim: int,
        out_dim: int,
        num_classes: int,
        mbon_compartments: int = 80,
        enable_dtep: bool = True,
        include_vpn_lh: bool = False,
    ) -> None:
        super().__init__()
        self.ol_dim = ol_dim
        self.kc_dim = kc_dim
        self.cx_dim = cx_dim
        self.out_dim = out_dim
        self.num_classes = num_classes
        self.mbon_compartments = mbon_compartments
        self.enable_dtep = enable_dtep
        self.include_vpn_lh = include_vpn_lh

        # Slow structural KC -> MBON (associative memory), Descending Out -> MBON,
        # and (for 2D retinotopic vision) Lateral Horn / Optic Glomeruli VPN -> LH/MBON convergence
        self.w_kc_mbon = nn.Linear(kc_dim, mbon_compartments, bias=False)
        self.w_out_mbon = nn.Linear(out_dim, mbon_compartments)
        self.w_lh_mbon = nn.Linear(ol_dim, mbon_compartments, bias=False) if include_vpn_lh else None
        self.mbon_norm = nn.LayerNorm(mbon_compartments)

        # PAM/PPL1 Dopaminergic Neuron (DAN) third-factor modulator circuit
        self.dan_encoder = nn.Sequential(
            nn.Linear(kc_dim + cx_dim, 48),
            nn.Tanh(),
            nn.Linear(48, mbon_compartments),
        )
        self.fast_lr = nn.Parameter(torch.tensor(0.22, dtype=torch.float32))
        self.readout = nn.Linear(mbon_compartments, num_classes)

        # Replay-free continual learning consolidation buffers (DAN synaptic precision & anchor)
        self.register_buffer("omega_kc_mbon", torch.zeros_like(self.w_kc_mbon.weight))
        self.register_buffer("anchor_kc_mbon", torch.zeros_like(self.w_kc_mbon.weight))
        self.register_buffer("omega_out_mbon", torch.zeros_like(self.w_out_mbon.weight))
        self.register_buffer("anchor_out_mbon", torch.zeros_like(self.w_out_mbon.weight))
        self.register_buffer("running_kc_energy", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("running_mbon_mean", torch.zeros(mbon_compartments, dtype=torch.float32), persistent=False)
        self.register_buffer("has_consolidated_tasks", torch.tensor(False, dtype=torch.bool))

    def forward(
        self,
        ol_state: torch.Tensor,
        kc_state: torch.Tensor,
        cx_state: torch.Tensor,
        out_state: torch.Tensor,
        silence_dan: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute DAN-modulated MBON compartment response and output logits."""
        mbon_base = self.w_kc_mbon(kc_state) + self.w_out_mbon(out_state)
        if self.w_lh_mbon is not None:
            mbon_base = mbon_base + self.w_lh_mbon(ol_state)

        kc_energy = kc_state.norm(dim=-1, keepdim=True)
        if self.training:
            with torch.no_grad():
                batch_e = kc_energy.mean()
                self.running_kc_energy.mul_(0.95).add_(0.05 * batch_e)

        if self.enable_dtep and not silence_dan:
            pre_elig = F.normalize(kc_state, p=2, dim=-1, eps=1e-5)
            post_elig = torch.tanh(mbon_base)
            energy_dev = (self.running_kc_energy - kc_energy) / (self.running_kc_energy + 1e-4)
            dan_raw = torch.tanh(self.dan_encoder(torch.cat([kc_state, cx_state], dim=-1)))
            delta_da = dan_raw * (1.0 + 0.5 * torch.tanh(energy_dev))
            eta = torch.clamp(F.softplus(self.fast_lr), 0.01, 0.75)
            elig_proj = self.w_kc_mbon(pre_elig) * post_elig
            mbon_mod = mbon_base + eta * delta_da * elig_proj
        else:
            delta_da = torch.zeros_like(mbon_base)
            mbon_mod = mbon_base

        mbon_act = F.gelu(self.mbon_norm(mbon_mod))
        if self.enable_dtep and bool(self.has_consolidated_tasks.item()):
            # APL/MBON mean-subtracted Turrigiano homeostatic cosine conductance after task consolidation
            m_tilde = F.normalize(mbon_act - self.running_mbon_mean.unsqueeze(0), p=2, dim=-1, eps=1e-5)
            w_norm = F.normalize(self.readout.weight, p=2, dim=-1, eps=1e-5)
            logits = 12.0 * F.linear(m_tilde, w_norm)
        else:
            logits = self.readout(mbon_act)

        if self.training and self.enable_dtep and bool(self.has_consolidated_tasks.item()) and hasattr(self, "_anchor_ro_w"):
            self._last_mbon_act = mbon_act
            with torch.no_grad():
                ltm_base = F.linear(kc_state, self.anchor_kc_mbon) + F.linear(out_state, self.anchor_out_mbon, self._anchor_out_b)
                if self.w_lh_mbon is not None and hasattr(self, "_anchor_lh"):
                    ltm_base = ltm_base + F.linear(ol_state, self._anchor_lh)
                if not silence_dan:
                    ltm_elig = F.linear(pre_elig, self.anchor_kc_mbon) * torch.tanh(ltm_base)
                    ltm_mod = ltm_base + eta.detach() * delta_da.detach() * ltm_elig
                else:
                    ltm_mod = ltm_base
                self._last_ltm_act = F.gelu(
                    F.layer_norm(ltm_mod, (self.mbon_compartments,), self._anchor_norm_w, self._anchor_norm_b)
                )

        return logits, {
            "mbon_act": mbon_act,
            "dan_signal": delta_da,
            "ol_eff": ol_state,
        }

    @torch.no_grad()
    def consolidate_task(
        self,
        ol_batches: torch.Tensor,
        kc_batches: torch.Tensor,
        cx_batches: torch.Tensor,
        out_batches: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        decay: float = 0.92,
    ) -> None:
        """Consolidate active KC/LH/Out->MBON & DAN-gated MBON->Output prototypes after finishing a task (zero replay)."""
        if not self.enable_dtep:
            return

        b_sz = float(max(kc_batches.shape[0], 1))
        mbon_base = self.w_kc_mbon(kc_batches) + self.w_out_mbon(out_batches)
        if self.w_lh_mbon is not None:
            mbon_base = mbon_base + self.w_lh_mbon(ol_batches)

        kc_energy = kc_batches.norm(dim=-1, keepdim=True)
        pre_elig = F.normalize(kc_batches, p=2, dim=-1, eps=1e-5)
        post_elig = torch.tanh(mbon_base)
        energy_dev = (self.running_kc_energy - kc_energy) / (self.running_kc_energy + 1e-4)
        dan_raw = torch.tanh(self.dan_encoder(torch.cat([kc_batches, cx_batches], dim=-1)))
        delta_da = dan_raw * (1.0 + 0.5 * torch.tanh(energy_dev))
        eta = torch.clamp(F.softplus(self.fast_lr), 0.01, 0.75)
        mbon_mod = mbon_base + eta * delta_da * (self.w_kc_mbon(pre_elig) * post_elig)
        mbon_act = F.gelu(self.mbon_norm(mbon_mod))

        if not bool(self.has_consolidated_tasks.item()):
            self.running_mbon_mean.copy_(mbon_act.mean(dim=0))
        else:
            self.running_mbon_mean.mul_(0.90).add_(0.10 * mbon_act.mean(dim=0))

        dan_mag = 0.35 + dan_raw.abs()  # [B, M]
        post_mag = post_elig.abs()      # [B, M]

        # Zonal PAM/PPL1 Dopaminergic MBON Compartment Recruitment (Aso et al., eLife 2014; Cohn et al., Neuron 2015)
        mbon_factor = dan_mag * (0.5 + post_mag)  # [B, M]
        if not hasattr(self, "_recruited_mbon"):
            self._recruited_mbon = torch.zeros(self.mbon_compartments, dtype=torch.float32, device=kc_batches.device)
        comp_score = mbon_factor.mean(dim=0) * (1.0 - 0.85 * self._recruited_mbon)
        q_zone = max(4, self.mbon_compartments // 5)
        _, top_zones = torch.topk(comp_score, k=min(q_zone, self.mbon_compartments))
        zonal_gate = torch.full((self.mbon_compartments, 1), 0.25, dtype=torch.float32, device=kc_batches.device)
        zonal_gate[top_zones, 0] = 1.0
        self._recruited_mbon[top_zones] = 1.0

        imp_kc = (torch.einsum("bm,bk->mk", mbon_factor, kc_batches.abs()) / b_sz) * zonal_gate
        imp_kc = imp_kc / torch.clamp(imp_kc.mean(), min=1e-6)

        imp_out = (torch.einsum("bm,bc->mc", mbon_factor, out_batches.abs()) / b_sz) * zonal_gate
        imp_out = imp_out / torch.clamp(imp_out.mean(), min=1e-6)

        imp_lh = None
        if self.w_lh_mbon is not None:
            imp_lh = (torch.einsum("bm,bo->mo", mbon_factor, ol_batches.abs()) / b_sz) * zonal_gate
            imp_lh = imp_lh / torch.clamp(imp_lh.mean(), min=1e-6)

        if not hasattr(self, "_cons_ch"):
            self._cons_ch = torch.zeros(self.num_classes, dtype=torch.float32, device=self.readout.weight.device)

        m_tilde = F.normalize(mbon_act - self.running_mbon_mean.unsqueeze(0), p=2, dim=-1, eps=1e-5)
        newly_tagged = torch.zeros(self.num_classes, dtype=torch.bool, device=self.readout.weight.device)

        if targets is not None:
            # Three-factor DAN-weighted Hebbian synaptic capture on active classes of current task (zero replay)
            for c_val in torch.unique(targets):
                c_idx = int(c_val.item())
                mask_c = targets == c_idx
                if mask_c.any():
                    newly_tagged[c_idx] = True
                    dan_gain = 1.0 + delta_da[mask_c].abs().mean(dim=-1, keepdim=True)
                    proto_c = F.normalize((dan_gain * m_tilde[mask_c]).mean(dim=0), p=2, dim=-1, eps=1e-5)
                    w_grad_c = F.normalize(self.readout.weight.data[c_idx], p=2, dim=-1, eps=1e-5)
                    captured = F.normalize(0.80 * proto_c + 0.20 * w_grad_c, p=2, dim=-1, eps=1e-5)
                    self.readout.weight.data[c_idx].copy_(captured)
        else:
            logits_pre = self.readout(mbon_act)
            ro_prob = F.softmax(logits_pre * 2.0, dim=-1).mean(dim=0)
            newly_tagged = (ro_prob > 0.15) & (self._cons_ch < 0.5)
            if newly_tagged.any():
                self.readout.weight.data[newly_tagged] = F.normalize(
                    self.readout.weight.data[newly_tagged], p=2, dim=-1, eps=1e-5
                )

        self.readout.bias.data.zero_()
        imp_ro_w = torch.ones_like(self.readout.weight.data)

        def _merge(old_om: torch.Tensor, old_anc: torch.Tensor, imp: torch.Tensor, param: torch.Tensor):
            new_om = decay * old_om + imp
            new_anc = (decay * old_om * old_anc + imp * param) / torch.clamp(new_om, min=1e-6)
            return new_om, new_anc

        if bool(self.has_consolidated_tasks.item()):
            om_kc, anc_kc = _merge(self.omega_kc_mbon, self.anchor_kc_mbon, imp_kc, self.w_kc_mbon.weight.data)
            self.omega_kc_mbon.copy_(om_kc)
            self.anchor_kc_mbon.copy_(anc_kc)

            om_out, anc_out = _merge(self.omega_out_mbon, self.anchor_out_mbon, imp_out, self.w_out_mbon.weight.data)
            self.omega_out_mbon.copy_(om_out)
            self.anchor_out_mbon.copy_(anc_out)

            if imp_lh is not None and self.w_lh_mbon is not None and hasattr(self, "_omega_lh"):
                self._omega_lh, self._anchor_lh = _merge(self._omega_lh, self._anchor_lh, imp_lh, self.w_lh_mbon.weight.data)

            if hasattr(self, "_omega_ro_w"):
                new_f = newly_tagged.float().unsqueeze(-1)
                self._anchor_ro_w = (1.0 - new_f) * self._anchor_ro_w + new_f * self.readout.weight.data
                self._omega_ro_w = (1.0 - new_f) * self._omega_ro_w + new_f * (1.0 + imp_ro_w)
        else:
            self.omega_kc_mbon.copy_(imp_kc)
            self.anchor_kc_mbon.copy_(self.w_kc_mbon.weight.data)
            self.omega_out_mbon.copy_(imp_out)
            self.anchor_out_mbon.copy_(self.w_out_mbon.weight.data)
            self._anchor_out_b = self.w_out_mbon.bias.data.clone()
            self._anchor_norm_w = self.mbon_norm.weight.data.clone()
            self._anchor_norm_b = self.mbon_norm.bias.data.clone()
            if imp_lh is not None and self.w_lh_mbon is not None:
                self._omega_lh = imp_lh.clone()
                self._anchor_lh = self.w_lh_mbon.weight.data.clone()
            self._omega_ro_w = 1.0 + imp_ro_w.clone()
            self._anchor_ro_w = self.readout.weight.data.clone()
            self.has_consolidated_tasks.fill_(True)

        self._cons_ch = torch.clamp(self._cons_ch + newly_tagged.float(), 0.0, 1.0)

    def consolidation_loss(self, strength: float = 35.0) -> torch.Tensor:
        """Compute local zonal-compartment dopaminergic synaptic & MBON LTM feature distillation penalty (zero replay)."""
        if not self.enable_dtep or not bool(self.has_consolidated_tasks.item()):
            return torch.tensor(0.0, device=self.w_kc_mbon.weight.device)
        loss_kc = 0.015 * (self.omega_kc_mbon * (self.w_kc_mbon.weight - self.anchor_kc_mbon) ** 2).sum()
        loss_out = 0.010 * (self.omega_out_mbon * (self.w_out_mbon.weight - self.anchor_out_mbon) ** 2).sum()
        loss_lh = torch.tensor(0.0, device=self.w_kc_mbon.weight.device)
        if self.w_lh_mbon is not None and hasattr(self, "_omega_lh"):
            loss_lh = 0.015 * (self._omega_lh * (self.w_lh_mbon.weight - self._anchor_lh) ** 2).sum()
        loss_ro = torch.tensor(0.0, device=self.w_kc_mbon.weight.device)
        cons_ch = getattr(self, "_cons_ch", None)
        if cons_ch is not None and hasattr(self, "_omega_ro_w"):
            w_norm = F.normalize(self.readout.weight, p=2, dim=-1, eps=1e-5)
            loss_ro = 2.50 * (cons_ch.unsqueeze(-1) * (w_norm - self._anchor_ro_w) ** 2).sum()
        loss_ltm = torch.tensor(0.0, device=self.w_kc_mbon.weight.device)
        if hasattr(self, "_last_mbon_act") and hasattr(self, "_last_ltm_act"):
            loss_ltm = 1.80 * (self._last_mbon_act - self._last_ltm_act).pow(2).mean()
        return strength * (loss_kc + loss_out + loss_lh + loss_ro + loss_ltm)
