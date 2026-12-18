"""Module 2: HMTD — Heterogeneous Multi-Timescale Neuropil Dynamics & Retinotopic Stem.

Implements:
1. `FlyVisRetinotopicStem`: Instantiates the empirical 65-cell-type Drosophila optic-lobe
   connectome (Lappalainen et al., Nature 2024) with histaminergic photoreceptor inversion,
   parallel ON (L1->Mi1/Tm3->T4) and OFF (L2/L3->Tm1/Tm2/Tm9->T5) opponent channels,
   center-surround lateral GABA/Glut divisive shunting inhibition, and multi-scale
   retinotopic Visual Projection Neuron (VPN) pooling.
2. `HeterogeneousMultiTimescaleDynamics`: Compartmental continuous-time leaky/liquid
   recurrent integration over the compiled FlyWire v783 whole-brain connectome across
   Optic Lobe (fast), Central Complex (medium ring-attractor), Mushroom Body (slow
   APL-inhibited sparse k-WTA Kenyon-Cell expansion), and Descending Output populations,
   with built-in virtual neurogenetics lesion hooks (APL, KC, CX, random neuron dropout).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flight.connectome.compiler import ConnectomeSubstrate, DaleSignedConductanceCompiler
from flight.connectome.loader import OpticLobeConnectome


@dataclass
class LesionConfig:
    """Virtual neurogenetics perturbation configuration for in-silico lesion studies."""

    silence_apl: bool = False          # Silences GABAergic APL global inhibition -> dense KC runaway
    ablate_kc_fraction: float = 0.0    # Fraction of Mushroom Body nodes silenced
    ablate_cx_fraction: float = 0.0    # Fraction of Central Complex nodes silenced
    silence_dan: bool = False          # Silences PAM/PPL1 Dopaminergic modulation in DTEP
    random_neuron_drop: float = 0.0    # Random whole-brain neuron dropout fraction in [0, 0.8]
    seed: int = 0


class FlyVisRetinotopicStem(nn.Module):
    """Empirical FlyVis-grounded R1-R6 (contrast) + R7-R8 (chromatic) ON/OFF retinotopic stem."""

    def __init__(
        self,
        optic: OpticLobeConnectome,
        in_channels: int = 3,
        out_dim: int = 96,
        enforce_dale: bool = True,
        enable_shunting: bool = True,
    ) -> None:
        super().__init__()
        self.enforce_dale = enforce_dale
        self.enable_shunting = enable_shunting and enforce_dale
        n_ol = len(optic.cell_types)
        self.n_ol = n_ol

        # Fan-in normalized empirical center & surround optic-lobe synapse matrices
        c_mat = np.log1p(optic.center_matrix.copy())
        s_mat = np.log1p(optic.surround_matrix.copy())
        c_deg = np.maximum((c_mat > 0).sum(axis=1, keepdims=True), 1.0)
        s_deg = np.maximum((s_mat > 0).sum(axis=1, keepdims=True), 1.0)
        c_norm = (c_mat / max(float(c_mat.max()), 1.0)) / np.sqrt(c_deg)
        s_norm = (s_mat / max(float(s_mat.max()), 1.0)) / np.sqrt(s_deg)

        self.register_buffer("ol_center_prior", torch.from_numpy(c_norm.astype(np.float32)))
        self.register_buffer("ol_surround_prior", torch.from_numpy(s_norm.astype(np.float32)))
        self.register_buffer("ol_edge_signs", torch.from_numpy(optic.edge_sign_matrix.astype(np.float32)))
        self.register_buffer("photo_idx", torch.from_numpy(optic.photoreceptor_indices))
        self.register_buffer("on_idx", torch.from_numpy(optic.lamina_on_indices))
        self.register_buffer("off_idx", torch.from_numpy(optic.lamina_off_indices))
        self.register_buffer("out_idx", torch.from_numpy(optic.output_projection_indices))

        surround_k = torch.tensor(
            [[0.125, 0.125, 0.125], [0.125, 0.0, 0.125], [0.125, 0.125, 0.125]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("surround_kernel", surround_k)

        n_photo = len(optic.photoreceptor_indices)
        n_r16 = max(1, (n_photo * 3) // 4)
        n_r78 = max(1, n_photo - n_r16)
        self.n_r16 = n_r16
        self.n_r78 = n_photo - n_r16

        # R1-R6 achromatic local-contrast ommatidia + R7-R8 chromatic shunted ommatidia (16x16 grid)
        self.r16_conv = nn.Conv2d(in_channels, self.n_r16, kernel_size=3, stride=2, padding=1, bias=False)
        if self.n_r78 > 0:
            self.r78_conv = nn.Conv2d(in_channels, self.n_r78, kernel_size=3, stride=2, padding=1, bias=False)
        else:
            self.r78_conv = None

        # High-acuity parallel lamina spatial stem (preserving fine retinotopic edges)
        self.lamina_fine = nn.Sequential(
            nn.Conv2d(in_channels * 2, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )

        self.ol_center_gain = nn.Parameter(torch.ones_like(self.ol_center_prior) * 1.15)
        self.ol_surround_gain = nn.Parameter(torch.ones_like(self.ol_surround_prior) * 0.75)
        self.logit_ol_shunt = nn.Parameter(torch.tensor(-0.85, dtype=torch.float32))

        n_vpn_in = (
            len(optic.lamina_on_indices)
            + len(optic.lamina_off_indices)
            + len(optic.output_projection_indices)
            + 32
        )
        g_out = next(g for g in (8, 6, 4, 3, 2, 1) if out_dim % g == 0)
        self.vpn_proj = nn.Sequential(
            nn.Conv2d(n_vpn_in, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.medulla_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
        )
        self.lobula_down = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
        )
        self.lobula_res = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(96, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(g_out, out_dim),
            nn.GELU(),
        )
        self.vpn_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process 2D visual input [B, C, H, W] into Visual Projection Neuron drive [B, out_dim]."""
        b = x.shape[0]

        # 1. R1-R6 Weber-Fechner local contrast adaptation + R7-R8 divisively shunted chromatic stream
        local_mean = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        if self.enable_shunting:
            local_std = torch.sqrt(F.avg_pool2d((x - local_mean) ** 2, kernel_size=5, stride=1, padding=2) + 0.08)
            x_contrast = (x - local_mean) / (1.0 + 0.35 * local_std)
            rms = torch.sqrt(x.pow(2).mean(dim=(1, 2, 3), keepdim=True) + 0.12)
            x_chroma = x / (0.85 + 0.15 * rms)
        else:
            x_contrast = x - local_mean
            x_chroma = x

        r16 = self.r16_conv(x_contrast)
        if self.r78_conv is not None:
            r78 = self.r78_conv(x_chroma)
            r_photo = torch.cat([r16, r78], dim=1)
        else:
            r_photo = r16

        fine_feat = self.lamina_fine(torch.cat([x_contrast, x_chroma], dim=1))
        _, _, h16, w16 = r_photo.shape

        ol_state = torch.zeros((b, self.n_ol, h16, w16), dtype=x.dtype, device=x.device)
        ol_state[:, self.photo_idx] = r_photo

        if self.enforce_dale:
            w_c = (2.2 * F.softplus(self.ol_center_gain) * self.ol_center_prior * self.ol_edge_signs).unsqueeze(-1).unsqueeze(-1)
            w_s = (1.6 * F.softplus(self.ol_surround_gain) * self.ol_surround_prior * self.ol_edge_signs).unsqueeze(-1).unsqueeze(-1)
        else:
            w_c = (self.ol_center_gain * (self.ol_center_prior > 0).float()).unsqueeze(-1).unsqueeze(-1)
            w_s = (self.ol_surround_gain * (self.ol_surround_prior > 0).float()).unsqueeze(-1).unsqueeze(-1)

        # 3-hop fast Lamina -> Medulla -> Lobula T4/T5 propagation via MKLDNN 1x1 & depthwise conv2d
        k_sur = self.surround_kernel.expand(self.n_ol, 1, 3, 3)
        shunt_strength = 0.5 * torch.sigmoid(self.logit_ol_shunt) if self.enable_shunting else None
        for _ in range(3):
            sur_act = F.conv2d(ol_state, k_sur, padding=1, groups=self.n_ol)
            tot_drive = F.conv2d(ol_state, w_c) + F.conv2d(sur_act, w_s)
            if shunt_strength is not None:
                inh_energy = torch.mean(F.relu(-tot_drive), dim=1, keepdim=True)
                tot_drive = tot_drive / (1.0 + shunt_strength * inh_energy)
            ol_state = 0.30 * ol_state + 0.70 * torch.tanh(tot_drive)
            ol_state[:, self.photo_idx] = r_photo

        on_feat = F.relu(ol_state[:, self.on_idx])
        off_feat = F.relu(-ol_state[:, self.off_idx]) if self.enforce_dale else F.relu(ol_state[:, self.off_idx])
        out_feat = ol_state[:, self.out_idx]
        vpn_map = torch.cat([on_feat, off_feat, out_feat, fine_feat], dim=1)

        h_med = self.vpn_proj(vpn_map)
        h_med = F.gelu(h_med + self.medulla_conv(h_med))
        h_lob = self.lobula_down(h_med)
        h_lob = F.gelu(h_lob + self.lobula_res(h_lob))
        out_map = self.out_proj(h_lob)
        pooled = 0.65 * out_map.mean(dim=(-2, -1)) + 0.35 * out_map.amax(dim=(-2, -1))
        return self.vpn_norm(pooled)


class HeterogeneousMultiTimescaleDynamics(nn.Module):
    """HMTD: Neuropil-stratified continuous-time dynamics with Mushroom Body APL sparse k-WTA."""

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        dscc: DaleSignedConductanceCompiler,
        heterogeneous_timescales: bool = True,
        enable_apl_kwta: bool = True,
        kwta_ratio: float = 0.12,
        recurrent_steps: int = 6,
    ) -> None:
        super().__init__()
        self.dscc = dscc
        self.num_nodes = dscc.num_nodes
        self.heterogeneous_timescales = heterogeneous_timescales
        self.enable_apl_kwta = enable_apl_kwta
        self.kwta_ratio = kwta_ratio
        self.recurrent_steps = recurrent_steps

        comp = substrate.compartment_ids.clone()
        self.register_buffer("compartment_ids", comp)
        self.register_buffer("ol_mask", (comp == 0))
        self.register_buffer("cx_mask", (comp == 1))
        self.register_buffer("mb_mask", (comp == 2))
        self.register_buffer("out_mask", (comp == 3))

        # Check if compartments are contiguously sorted [0..0, 1..1, 2..2, 3..3] for zero-copy slicing
        comp_np = comp.cpu().numpy()
        is_sorted = bool(np.all(comp_np[:-1] <= comp_np[1:]))
        self._use_slices = is_sorted
        if is_sorted:
            def _bounds(cid: int) -> slice:
                idx = np.where(comp_np == cid)[0]
                return slice(int(idx[0]), int(idx[-1]) + 1) if len(idx) > 0 else slice(0, 0)
            self.ol_slice = _bounds(0)
            self.cx_slice = _bounds(1)
            self.mb_slice = _bounds(2)
            self.out_slice = _bounds(3)

        # Biophysical compartmental membrane leak bands [alpha_min, alpha_max]
        # (Chaudhuri et al., Neuron 2015: single neurons have physiological membrane leaks >= 0.22;
        # multi-second persistence emerges from critical intra-neuropil recurrent attractors!)
        alpha_min = torch.full((self.num_nodes,), 0.50, dtype=torch.float32)
        alpha_max = torch.full((self.num_nodes,), 0.50, dtype=torch.float32)
        if heterogeneous_timescales:
            for idx in range(self.num_nodes):
                c = int(comp[idx].item())
                if c == 0:      # Sensory / VPN / ALPN: fast [0.65, 0.88]
                    alpha_min[idx], alpha_max[idx] = 0.65, 0.88
                elif c == 1:    # Central Complex: medium attractor [0.22, 0.40]
                    alpha_min[idx], alpha_max[idx] = 0.22, 0.40
                elif c == 2:    # Mushroom Body (KC cAMP/Rutabaga): slow working memory [0.04, 0.11]
                    alpha_min[idx], alpha_max[idx] = 0.04, 0.11
                else:           # Descending / Output: fast premotor [0.38, 0.58]
                    alpha_min[idx], alpha_max[idx] = 0.38, 0.58

        self.register_buffer("alpha_min", alpha_min)
        self.register_buffer("alpha_max", alpha_max)

        gen = torch.Generator().manual_seed(2027)
        init_raw = 0.35 * torch.randn(self.num_nodes, generator=gen)
        if heterogeneous_timescales:
            self.logit_alpha = nn.Parameter(init_raw)
        else:
            self.register_buffer("logit_alpha", torch.zeros(self.num_nodes, dtype=torch.float32))

        init_bias = torch.full((self.num_nodes,), 0.08 if dscc.enforce_dale else 0.0, dtype=torch.float32)
        if dscc.enforce_dale:
            init_bias[comp == 3] = 0.28
        self.bias = nn.Parameter(init_bias)
        self.apl_gain = nn.Parameter(torch.tensor(0.85, dtype=torch.float32))

    def get_alpha(self) -> torch.Tensor:
        if not self.heterogeneous_timescales:
            return self.alpha_min
        u = torch.sigmoid(self.logit_alpha)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * u

    def _somatic_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.dscc.enforce_dale:
            return torch.tanh(F.relu(x))
        return torch.tanh(x)

    def _apply_apl_kwta(self, h_mb: torch.Tensor, silence_apl: bool = False) -> torch.Tensor:
        """GABAergic APL feedback inhibition enforcing non-negative sparse Kenyon-Cell expansion coding."""
        act = F.relu(h_mb)
        if not self.enable_apl_kwta or silence_apl or act.shape[1] < 4:
            return self._somatic_activation(h_mb)

        k = max(2, int(round(self.kwta_ratio * act.shape[1])))
        topk_vals, _ = torch.topk(act, k=min(k + 1, act.shape[1]), dim=-1)
        thresh = topk_vals[:, -1:]
        gain = 0.80 + 0.20 * torch.sigmoid(self.apl_gain)
        sparse_kc = F.relu(act - gain * thresh)
        rms = torch.sqrt(sparse_kc.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return sparse_kc / (1.0 + 0.65 * rms)

    def step(
        self,
        h: torch.Tensor,
        drive: torch.Tensor,
        lesion: Optional[LesionConfig] = None,
        drop_mask: Optional[torch.Tensor] = None,
        compiled_weights: Optional[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Advance whole-brain connectome state by one biological Δt integration step."""
        alpha = self.get_alpha().unsqueeze(0)  # [1, N]
        if compiled_weights is not None:
            w_eff, w_shunt, beta = compiled_weights
            syn_drive = self.dscc.apply_compiled(h, drive, w_eff, w_shunt, beta) + self.bias.unsqueeze(0)
        else:
            syn_drive = self.dscc(h, drive) + self.bias.unsqueeze(0)

        silence_apl = bool(lesion.silence_apl) if lesion is not None else False
        if self._use_slices and (self.mb_slice.stop > self.mb_slice.start):
            s0, s1 = self.mb_slice.start, self.mb_slice.stop
            parts = []
            if s0 > 0:
                parts.append(self._somatic_activation(syn_drive[:, :s0]))
            parts.append(self._apply_apl_kwta(syn_drive[:, s0:s1], silence_apl=silence_apl))
            if s1 < self.num_nodes:
                parts.append(self._somatic_activation(syn_drive[:, s1:]))
            h_cand = torch.cat(parts, dim=-1)
        else:
            h_cand = self._somatic_activation(syn_drive)
            if self.mb_mask.any():
                mb_act = self._apply_apl_kwta(syn_drive[:, self.mb_mask], silence_apl=silence_apl)
                h_cand = h_cand.clone()
                h_cand[:, self.mb_mask] = mb_act

        h_next = (1.0 - alpha) * h + alpha * h_cand
        if drop_mask is not None:
            h_next = h_next * drop_mask
        return h_next

    def build_lesion_mask(self, batch_size: int, device: torch.device, lesion: Optional[LesionConfig]) -> Optional[torch.Tensor]:
        if lesion is None:
            return None
        if (
            lesion.ablate_kc_fraction <= 0.0
            and lesion.ablate_cx_fraction <= 0.0
            and lesion.random_neuron_drop <= 0.0
        ):
            return None

        rng = np.random.default_rng(lesion.seed)
        keep = np.ones(self.num_nodes, dtype=np.float32)

        if lesion.ablate_kc_fraction > 0.0:
            mb_idx = np.where(self.mb_mask.cpu().numpy())[0]
            n_drop = int(round(lesion.ablate_kc_fraction * len(mb_idx)))
            if n_drop > 0:
                keep[rng.choice(mb_idx, size=min(n_drop, len(mb_idx)), replace=False)] = 0.0

        if lesion.ablate_cx_fraction > 0.0:
            cx_idx = np.where(self.cx_mask.cpu().numpy())[0]
            n_drop = int(round(lesion.ablate_cx_fraction * len(cx_idx)))
            if n_drop > 0:
                keep[rng.choice(cx_idx, size=min(n_drop, len(cx_idx)), replace=False)] = 0.0

        if lesion.random_neuron_drop > 0.0:
            n_drop = int(round(lesion.random_neuron_drop * self.num_nodes))
            if n_drop > 0:
                keep[rng.choice(self.num_nodes, size=min(n_drop, self.num_nodes), replace=False)] = 0.0

        return torch.from_numpy(keep).to(device).unsqueeze(0).expand(batch_size, -1)

    def forward(
        self,
        drive: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        steps: Optional[int] = None,
        lesion: Optional[LesionConfig] = None,
        return_sequence: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Integrate connectome dynamics over `steps` recurrent transitions."""
        is_seq = drive.dim() == 3
        b = drive.shape[0]
        h = torch.zeros((b, self.num_nodes), dtype=drive.dtype, device=drive.device) if h0 is None else h0
        drop_mask = self.build_lesion_mask(b, drive.device, lesion)

        w_eff, w_shunt = self.dscc.compiled_weight_matrix()
        beta = (0.5 * torch.sigmoid(self.dscc.logit_shunt_beta)) if w_shunt is not None else None
        cw = (w_eff, w_shunt, beta)

        active_fracs = []
        seq_states = [] if (is_seq and return_sequence) else None
        if is_seq:
            t_len = drive.shape[1]
            h_sum = torch.zeros_like(h)
            for t in range(t_len):
                h = self.step(h, drive[:, t, :], lesion=lesion, drop_mask=drop_mask, compiled_weights=cw)
                if seq_states is not None:
                    seq_states.append(h)
                if t >= max(0, t_len - 4):
                    h_sum = h_sum + h
                active_fracs.append((h.abs() > 0.05).float().mean())
            h_read = torch.stack(seq_states, dim=1) if seq_states is not None else (h_sum / float(min(4, t_len)))
        else:
            k_steps = self.recurrent_steps if steps is None else steps
            h_sum = torch.zeros_like(h)
            for k in range(k_steps):
                h = self.step(h, drive, lesion=lesion, drop_mask=drop_mask, compiled_weights=cw)
                if k >= max(0, k_steps - 2):
                    h_sum = h_sum + h
                active_fracs.append((h.abs() > 0.05).float().mean())
            h_read = h_sum / float(min(2, k_steps))

        if self._use_slices:
            ol_s = h_read[..., self.ol_slice]
            cx_s = h_read[..., self.cx_slice]
            mb_s = h_read[..., self.mb_slice]
            out_s = h_read[..., self.out_slice]
            ol_keep = drop_mask[:, self.ol_slice] if drop_mask is not None else None
        else:
            ol_s = h_read[..., self.ol_mask]
            cx_s = h_read[..., self.cx_mask]
            mb_s = h_read[..., self.mb_mask]
            out_s = h_read[..., self.out_mask]
            ol_keep = drop_mask[:, self.ol_mask] if drop_mask is not None else None

        mb_sparsity = 1.0 - (mb_s.abs() > 1e-4).float().mean()
        overall_active = torch.stack(active_fracs).mean()

        return h_read, {
            "final_state": h,
            "ol_state": ol_s,
            "cx_state": cx_s,
            "mb_state": mb_s,
            "out_state": out_s,
            "ol_keep_mask": ol_keep,
            "mb_sparsity": mb_sparsity,
            "overall_active_fraction": overall_active,
        }
