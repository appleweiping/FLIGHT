"""External Mainstream & Bio-Inspired Top-Conference Baselines (Parameter-Matched).

Implements:
1. `CfCLiquidBaseline` (Hasani et al., Nature Machine Intelligence 2022): Closed-form
   Continuous-Time Liquid Neural Network.
2. `LIFSNNBaseline` (Neftci et al. 2019; Fang et al., NeurIPS 2021): Multi-step Leaky
   Integrate-and-Fire Spiking Neural Network with arctangent surrogate gradients.
3. `BioESNBaseline` (Morra et al., Natural Computing 2025): Spectral-radius-normalized
   connectome Echo-State Reservoir with trainable readout.
4. `ResNetCompactBaseline` (He et al., CVPR 2016) & `DeiTCompactBaseline` (Dosovitskiy et al., ICLR 2021):
   Parameter-matched residual ConvNet / 1D-ResNet and Transformer encoders.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flight.connectome.compiler import ConnectomeSubstrate
from flight.baselines.connectome_competitors import _StandardConvStem


class _AtanSpikeFn(torch.autograd.Function):
    """Heaviside spike function with smooth arctangent surrogate derivative."""

    @staticmethod
    def forward(ctx, mem_minus_thresh: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(mem_minus_thresh)
        return (mem_minus_thresh >= 0.0).to(mem_minus_thresh.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (u,) = ctx.saved_tensors
        alpha = 2.0
        grad = (alpha / 2.0) / (1.0 + (math.pi / 2.0 * alpha * u) ** 2)
        return grad_output * grad


class CfCLiquidCell(nn.Module):
    """Hasani et al. (2022) Closed-form Continuous-time (CfC) liquid cell."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        cat_dim = input_size + hidden_size
        self.backbone = nn.Sequential(nn.Linear(cat_dim, hidden_size), nn.SiLU())
        self.ff1 = nn.Linear(hidden_size, hidden_size)
        self.ff2 = nn.Linear(hidden_size, hidden_size)
        self.time_a = nn.Linear(hidden_size, hidden_size)
        self.time_b = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        z = self.backbone(torch.cat([x, h], dim=-1))
        f_gate = torch.sigmoid(-(self.time_a(z) * dt + self.time_b(z)))
        h1 = torch.tanh(self.ff1(z))
        h2 = torch.tanh(self.ff2(z))
        return f_gate * h1 + (1.0 - f_gate) * h2


class CfCLiquidBaseline(nn.Module):
    """Parameter-matched Closed-form Continuous-time Liquid Network baseline."""

    def __init__(
        self,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        hidden_dim: int = 192,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        if mode == "vision":
            self.stem = _StandardConvStem(in_channels, 128)
            in_d = 128
        else:
            self.stem = None
            in_d = seq_input_dim

        self.cell1 = CfCLiquidCell(in_d, hidden_dim)
        self.cell2 = CfCLiquidCell(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        b = x.shape[0]
        h1 = torch.zeros((b, self.hidden_dim), dtype=x.dtype, device=x.device)
        h2 = torch.zeros((b, self.hidden_dim), dtype=x.dtype, device=x.device)
        if self.mode == "vision":
            u = self.stem(x)
            for _ in range(4):
                h1 = self.cell1(u, h1)
                h2 = self.cell2(h1, h2)
            return self.head(h2)

        if x.dim() == 2:
            x = x.unsqueeze(1)
        outs = []
        for step in range(x.shape[1]):
            h1 = self.cell1(x[:, step, :], h1)
            h2 = self.cell2(h1, h2)
            if return_sequence:
                outs.append(h2)
        if return_sequence:
            return self.head(torch.stack(outs, dim=1))
        return self.head(h2)


class LIFSNNBaseline(nn.Module):
    """Surrogate-gradient Leaky Integrate-and-Fire Spiking Neural Network baseline."""

    def __init__(
        self,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        hidden_dim: int = 256,
        time_steps: int = 6,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.hidden_dim = hidden_dim
        self.time_steps = time_steps
        self.beta = 0.75
        self.thresh = 1.0

        if mode == "vision":
            self.stem = _StandardConvStem(in_channels, 128)
            in_d = 128
        else:
            self.stem = None
            in_d = seq_input_dim

        self.fc1 = nn.Linear(in_d, hidden_dim)
        self.rec1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        b = x.shape[0]
        mem1 = torch.zeros((b, self.hidden_dim), dtype=x.dtype, device=x.device)
        mem2 = torch.zeros((b, self.hidden_dim), dtype=x.dtype, device=x.device)
        spk1 = torch.zeros_like(mem1)
        spk_acc = torch.zeros_like(mem2)

        if self.mode == "vision":
            u = self.stem(x)
            for _ in range(self.time_steps):
                cur1 = self.fc1(u) + 0.35 * self.rec1(spk1)
                mem1 = self.beta * mem1 + cur1
                spk1 = _AtanSpikeFn.apply(mem1 - self.thresh)
                mem1 = mem1 * (1.0 - spk1)

                mem2 = self.beta * mem2 + self.fc2(spk1)
                spk2 = _AtanSpikeFn.apply(mem2 - self.thresh)
                mem2 = mem2 * (1.0 - spk2)
                spk_acc = spk_acc + spk2
            return self.head(spk_acc / float(self.time_steps))

        if x.dim() == 2:
            x = x.unsqueeze(1)
        t_len = x.shape[1]
        seq_outs = []
        for step in range(t_len):
            cur1 = self.fc1(x[:, step, :]) + 0.35 * self.rec1(spk1)
            mem1 = self.beta * mem1 + cur1
            spk1 = _AtanSpikeFn.apply(mem1 - self.thresh)
            mem1 = mem1 * (1.0 - spk1)

            mem2 = self.beta * mem2 + self.fc2(spk1)
            spk2 = _AtanSpikeFn.apply(mem2 - self.thresh)
            mem2 = mem2 * (1.0 - spk2)
            if return_sequence:
                seq_outs.append(0.5 * mem2 + 0.5 * spk2)
            if step >= max(0, t_len - 4):
                spk_acc = spk_acc + spk2
        if return_sequence:
            return self.head(torch.stack(seq_outs, dim=1))
        return self.head(spk_acc / float(min(4, t_len)))


class BioESNBaseline(nn.Module):
    """Morra et al. (Nat. Comput. 2025) Connectome-Constrained Echo-State Reservoir."""

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        spectral_radius: float = 0.95,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.mode = mode
        n = int(substrate.binary_adj.shape[0])
        self.num_nodes = n

        gen = torch.Generator().manual_seed(seed)
        raw_w = torch.randn((n, n), generator=gen) * substrate.binary_adj
        eig_max = torch.linalg.eigvals(raw_w).abs().max().item()
        scaled_w = raw_w * (spectral_radius / max(eig_max, 1e-4))
        self.register_buffer("w_res", scaled_w)

        if mode == "vision":
            self.stem = _StandardConvStem(in_channels, 96)
            in_d = 96
        else:
            self.stem = None
            in_d = seq_input_dim

        w_in = torch.randn((n, in_d), generator=gen) * (1.0 / math.sqrt(in_d))
        self.register_buffer("w_in", w_in)
        self.readout = nn.Sequential(
            nn.LayerNorm(n),
            nn.Linear(n, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        b = x.shape[0]
        h = torch.zeros((b, self.num_nodes), dtype=x.dtype, device=x.device)
        if self.mode == "vision":
            u = F.linear(self.stem(x), self.w_in)
            for _ in range(6):
                h = 0.4 * h + 0.6 * torch.tanh(u + F.linear(h, self.w_res))
            return self.readout(h)

        if x.dim() == 2:
            x = x.unsqueeze(1)
        outs = []
        for step in range(x.shape[1]):
            u = F.linear(x[:, step, :], self.w_in)
            h = 0.35 * h + 0.65 * torch.tanh(u + F.linear(h, self.w_res))
            if return_sequence:
                outs.append(h)
        if return_sequence:
            return self.readout(torch.stack(outs, dim=1))
        return self.readout(h)


class _BasicResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.short = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)) + self.short(x)
        return F.relu(out)


class ResNetCompactBaseline(nn.Module):
    """Parameter-matched Compact ResNet (2D ConvNet for vision, Temporal GRU for sequence)."""

    def __init__(
        self,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.mode = mode
        if mode == "vision":
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            )
            self.layer1 = _BasicResBlock(32, 48, stride=2)
            self.layer2 = _BasicResBlock(48, 80, stride=2)
            self.layer3 = _BasicResBlock(80, 112, stride=2)
            self.fc = nn.Linear(112, num_classes)
        else:
            self.gru = nn.GRU(seq_input_dim, 160, num_layers=2, batch_first=True)
            self.fc = nn.Linear(160, num_classes)

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        if self.mode == "vision":
            h = self.stem(x)
            h = self.layer3(self.layer2(self.layer1(h)))
            return self.fc(h.mean(dim=(-2, -1)))
        if x.dim() == 2:
            x = x.unsqueeze(1)
        seq_out, h_n = self.gru(x)
        if return_sequence:
            return self.fc(seq_out)
        return self.fc(h_n[-1])


class DeiTCompactBaseline(nn.Module):
    """Parameter-matched Compact Vision / Causal Sequence Transformer baseline."""

    def __init__(
        self,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        embed_dim: int = 96,
        num_heads: int = 4,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.embed_dim = embed_dim
        if mode == "vision":
            self.patch = nn.Conv2d(in_channels, embed_dim, kernel_size=4, stride=4)
            max_len = 65
        else:
            self.patch = nn.Linear(seq_input_dim, embed_dim)
            max_len = 256

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        b = x.shape[0]
        if self.mode == "vision":
            tok = self.patch(x).flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(b, -1, -1)
            seq = torch.cat([cls, tok], dim=1)
            pos = self.pos_embed[:, : seq.shape[1], :]
            out = self.norm(self.encoder(seq + pos))
            return self.head(out[:, 0])

        if x.dim() == 2:
            x = x.unsqueeze(1)
        tok = self.patch(x)
        t_len = tok.shape[1]
        if return_sequence:
            pos = self.pos_embed[:, :t_len, :]
            causal_mask = torch.triu(torch.full((t_len, t_len), float("-inf"), device=x.device), diagonal=1)
            out = self.norm(self.encoder(tok + pos, mask=causal_mask))
            return self.head(out)

        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls, tok], dim=1)
        pos = self.pos_embed[:, : seq.shape[1], :]
        out = self.norm(self.encoder(seq + pos))
        return self.head(out[:, 0])
