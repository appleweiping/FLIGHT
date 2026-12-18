"""Unified FLIGHT Architecture across Vision, Sequential Streams, Grounded Reasoning & Continual Learning."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from flight.connectome.compiler import ConnectomeSubstrate, DaleSignedConductanceCompiler
from flight.connectome.loader import OpticLobeConnectome
from flight.modules.dynamics import (
    FlyVisRetinotopicStem,
    HeterogeneousMultiTimescaleDynamics,
    LesionConfig,
)
from flight.modules.plasticity import DopaminergicEligibilityPlasticity


class FLIGHTNetwork(nn.Module):
    """FLIGHT: Fly-Connectome Inhibition-Gated Heterogeneous Timescale Network.

    Unifies:
      - DSCC: Dale-Signed Synaptic Conductance Compiler (neurotransmitter polarity + divisive shunting)
      - HMTD: Heterogeneous Multi-Timescale Neuropil Dynamics (Optic Lobe -> Central Complex -> Mushroom Body APL k-WTA)
      - DTEP: Dopaminergic Three-Factor Eligibility Plasticity (test-time OOD calibration & replay-free consolidation)

    Supports two primary sensory interfaces over the compiled FlyWire v783 mesoscale substrate:
      1. `mode="vision"`: 2D natural/biomedical images via `FlyVisRetinotopicStem` -> Compartment 0 (Optic/VPN)
      2. `mode="sequence"`: 1D temporal & grounded multimodal sequences [B, T, D_in] -> Compartment 0 (Sensory Afferents)
    """

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        optic: Optional[OpticLobeConnectome] = None,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        mbon_compartments: int = 64,
        recurrent_steps: int = 6,
        enforce_dale: bool = True,
        enable_shunting: bool = True,
        heterogeneous_timescales: bool = True,
        enable_apl_kwta: bool = True,
        enable_dtep: bool = True,
        kwta_ratio: float = 0.12,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.num_nodes = int(substrate.binary_adj.shape[0])

        self.dscc = DaleSignedConductanceCompiler(
            substrate=substrate,
            enforce_dale=enforce_dale,
            enable_shunting=enable_shunting,
            init_seed=init_seed,
        )
        self.hmtd = HeterogeneousMultiTimescaleDynamics(
            substrate=substrate,
            dscc=self.dscc,
            heterogeneous_timescales=heterogeneous_timescales,
            enable_apl_kwta=enable_apl_kwta,
            kwta_ratio=kwta_ratio,
            recurrent_steps=recurrent_steps,
        )

        sensory_indices = torch.where(substrate.compartment_ids == 0)[0]
        cx_indices = torch.where(substrate.compartment_ids == 1)[0]
        mb_indices = torch.where(substrate.compartment_ids == 2)[0]
        out_indices = torch.where(substrate.compartment_ids == 3)[0]

        self.register_buffer("sensory_indices", sensory_indices)
        self.register_buffer("cx_indices", cx_indices)
        n_sens = int(sensory_indices.numel())
        n_cx = int(cx_indices.numel())

        if mode == "vision":
            assert optic is not None, "OpticLobeConnectome required for vision mode"
            self.stem = FlyVisRetinotopicStem(
                optic=optic,
                in_channels=in_channels,
                out_dim=n_sens,
                enforce_dale=enforce_dale,
                enable_shunting=enable_shunting,
            )
            self._split_dim = 0
            self.seq_sym_enc = None
            self.seq_encoder = None
        else:
            self.stem = None
            # Strict Compartment-0 afferent routing:
            # For Grounded-FlyComp (seq_input_dim == 56: 24 mechanosensory leg channels + 32 lexical channels),
            # partition Compartment 0 into disjoint mechanosensory vs. lexical receptor subpopulations.
            # For single-stream tasks (Bounded-Addition=47, sCIFAR=96, psMNIST=16), encode jointly into Compartment 0.
            if seq_input_dim == 56 and n_sens >= 48:
                self._split_dim = 24
                self._half_sens = 48
                self.somatotopic_gain = nn.Parameter(torch.ones(48, dtype=torch.float32) * 1.25)
                self.somatotopic_bias = nn.Parameter(torch.zeros(48, dtype=torch.float32))
                self.seq_sym_enc = nn.Linear(seq_input_dim - 24, n_sens - 48)
                self.seq_encoder = None
            elif seq_input_dim in (16, 96):
                # Continuous visual temporal streams (sCIFAR-10 row scan / psMNIST patch scan):
                # Lamina L1/L2 ON/OFF opponent channels + Medulla/Lobula T4/T5 temporal-contrast channels
                self._split_dim = 0
                self._half_sens = 0
                self._visual_stream = True
                self.somatotopic_gain = None
                self.somatotopic_bias = None
                self.seq_sym_enc = None
                self.seq_encoder = nn.Sequential(
                    nn.LayerNorm(seq_input_dim * 4),
                    nn.Linear(seq_input_dim * 4, n_sens * 2),
                    nn.GELU(),
                    nn.Linear(n_sens * 2, n_sens),
                )
            else:
                self._split_dim = 0
                self._half_sens = 0
                self._visual_stream = False
                self.somatotopic_gain = None
                self.somatotopic_bias = None
                self.seq_encoder = nn.Linear(seq_input_dim, n_sens)
                self.seq_sym_enc = None

        is_vis_pathway = (mode == "vision") or getattr(self, "_visual_stream", False)
        self.dtep = DopaminergicEligibilityPlasticity(
            ol_dim=n_sens,
            kc_dim=int(mb_indices.numel()),
            cx_dim=n_cx,
            out_dim=int(out_indices.numel()),
            num_classes=num_classes,
            mbon_compartments=mbon_compartments,
            enable_dtep=enable_dtep,
            include_vpn_lh=is_vis_pathway,
        )

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        lesion: Optional[LesionConfig] = None,
        return_diagnostics: bool = False,
        return_sequence: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]] | torch.Tensor:
        if self.mode == "vision":
            sens_feat = self.stem(x)  # [B, n_sens]
            drive = torch.zeros((x.shape[0], self.num_nodes), dtype=x.dtype, device=x.device)
            drive[:, self.sensory_indices] = F.softplus(sens_feat) if self.dscc.enforce_dale else sens_feat
        else:
            sens_feat = None
            if x.dim() == 2:
                x = x.unsqueeze(1)
            b, t, _ = x.shape
            drive = torch.zeros((b, t, self.num_nodes), dtype=x.dtype, device=x.device)
            if self._split_dim > 0 and self.somatotopic_gain is not None and self.seq_sym_enc is not None:
                x_rep = x[:, :, : self._split_dim].repeat_interleave(2, dim=-1)  # [B, T, 48]
                g = F.softplus(self.somatotopic_gain) if self.dscc.enforce_dale else self.somatotopic_gain
                s_part = x_rep * g + (F.relu(self.somatotopic_bias) if self.dscc.enforce_dale else self.somatotopic_bias)
                w_raw = self.seq_sym_enc(x[:, :, self._split_dim :])
                w_part = F.relu(w_raw) if self.dscc.enforce_dale else w_raw
                drive[:, :, self.sensory_indices[: self._half_sens]] = s_part
                drive[:, :, self.sensory_indices[self._half_sens :]] = w_part
            elif getattr(self, "_visual_stream", False):
                dx = torch.zeros_like(x)
                if t > 1:
                    dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
                opp = torch.cat([F.relu(x), F.relu(-x), F.relu(dx), F.relu(-dx)], dim=-1)
                raw_aff = self.seq_encoder(opp)
                sens_seq = F.softplus(raw_aff) if self.dscc.enforce_dale else raw_aff
                drive[:, :, self.sensory_indices] = sens_seq
            else:
                sens_seq = self.seq_encoder(x)
                drive[:, :, self.sensory_indices] = sens_seq

        _, h_diag = self.hmtd(drive, lesion=lesion, return_sequence=return_sequence)
        silence_dan = bool(lesion.silence_dan) if lesion is not None else False
        ol_keep = h_diag.get("ol_keep_mask")
        sens_eff = (sens_feat * ol_keep) if (sens_feat is not None and ol_keep is not None) else sens_feat
        ol_out = (h_diag["ol_state"] + sens_eff) if sens_eff is not None else h_diag["ol_state"]
        logits, dtep_diag = self.dtep(
            ol_state=ol_out,
            kc_state=h_diag["mb_state"],
            cx_state=h_diag["cx_state"],
            out_state=h_diag["out_state"],
            silence_dan=silence_dan,
        )

        if return_diagnostics:
            merged = {**h_diag, **dtep_diag}
            return logits, merged
        return logits
