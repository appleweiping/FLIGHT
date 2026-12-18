"""2024-2026 Connectome-Constrained Competitor Baselines.

Implements parameter-matched faithful architectures for:
1. `FlyVisDMNBaseline` (Lappalainen et al., Nature 2024): Optic-lobe 65-cell-type deep
   mechanistic network without central-brain CX/MB circuits or dopaminergic plasticity.
2. `ConnectomeXBaseline` / `FlyVision` (Li et al., arXiv:2610.08418, Oct 2026): Parallel
   ON/OFF stem + unsigned recurrent population graph block + low-frequency spatial branch.
3. `MaleCNSUnsignedRNN` (Cho, Kang & Kim, arXiv:2610.10014, Oct 2026): Fixed global leak
   alpha=0.5, unconstrained real scalar per directed connectome edge, 1/sqrt(d_in) scaling.
4. `FlyGMGraphNet` (Jin et al., arXiv:2602.17997, Jun 2026): Whole-brain connectomic
   directed message-passing graph neural network.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from flight.connectome.compiler import ConnectomeSubstrate
from flight.connectome.loader import OpticLobeConnectome
from flight.modules.dynamics import FlyVisRetinotopicStem


class _StandardConvStem(nn.Module):
    """Parameter-matched visual encoder stem for baselines without FlyVis shunting."""

    def __init__(self, in_channels: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 80, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(80),
            nn.GELU(),
            nn.Conv2d(80, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x)
        return feat.mean(dim=(-2, -1))


class FlyVisDMNBaseline(nn.Module):
    """Lappalainen et al. (Nature 2024) optic-lobe-only Deep Mechanistic Network baseline."""

    def __init__(
        self,
        optic: OpticLobeConnectome,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.mode = mode
        if mode == "vision":
            self.stem = FlyVisRetinotopicStem(
                optic=optic,
                in_channels=in_channels,
                out_dim=128,
                enforce_dale=True,
                enable_shunting=False,
            )
            in_d = 128
        else:
            self.stem = None
            n_ol = len(optic.cell_types)
            self.seq_in = nn.Linear(seq_input_dim, n_ol)
            syn = torch.from_numpy((optic.synapse_matrix > 0).astype("float32"))
            signs = torch.from_numpy(optic.edge_sign_matrix.astype("float32"))
            self.register_buffer("ol_mask", syn)
            self.register_buffer("ol_signs", signs)
            self.ol_theta = nn.Parameter(torch.randn_like(syn) * 0.25)
            in_d = n_ol

        self.head = nn.Sequential(
            nn.Linear(in_d, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        if self.mode == "vision":
            z = self.stem(x)
            return self.head(z)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        b, t, _ = x.shape
        h = torch.zeros((b, self.ol_mask.shape[0]), dtype=x.dtype, device=x.device)
        w = F.softplus(self.ol_theta) * self.ol_mask * self.ol_signs / 5.0
        states = []
        for step in range(t):
            u = self.seq_in(x[:, step, :])
            h = 0.5 * h + 0.5 * torch.tanh(u + F.linear(h, w))
            if return_sequence:
                states.append(h)
        if return_sequence:
            return self.head(torch.stack(states, dim=1))
        return self.head(h)


class ConnectomeXBaseline(nn.Module):
    """Li et al. (arXiv:2610.08418, Oct 2026) ConnectomeX / FlyVision architecture."""

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.mode = mode
        n = int(substrate.binary_adj.shape[0])
        self.num_nodes = n

        mask = substrate.binary_adj.clone()
        deg = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        self.register_buffer("norm_mask", mask * torch.rsqrt(deg))
        self.graph_weight = nn.Parameter(torch.randn(n, n) * 0.35)

        sens_idx = torch.where(substrate.compartment_ids == 0)[0]
        out_idx = torch.where(substrate.compartment_ids == 3)[0]
        self.register_buffer("sens_idx", sens_idx)
        self.register_buffer("out_idx", out_idx)
        n_sens = int(sens_idx.numel())
        n_out = int(out_idx.numel())

        if mode == "vision":
            self.on_conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
            self.off_conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
            self.low_freq = nn.Sequential(
                nn.AvgPool2d(kernel_size=4, stride=4),
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.spatial_fuse = nn.Sequential(
                nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(96),
                nn.GELU(),
            )
            self.to_graph = nn.Linear(96 + 32, n_sens)
            self._split_dim = 0
            self._half_sens = 0
            self.soma_gain = None
            self.soma_bias = None
            self.seq_sym = None
        else:
            if seq_input_dim == 56 and n_sens >= 48:
                self._split_dim = 24
                self._half_sens = 48
                self.soma_gain = nn.Parameter(torch.ones(48, dtype=torch.float32))
                self.soma_bias = nn.Parameter(torch.zeros(48, dtype=torch.float32))
                self.seq_sym = nn.Linear(seq_input_dim - 24, n_sens - 48)
                self.to_graph = None
            else:
                self._split_dim = 0
                self._half_sens = 0
                self.soma_gain = None
                self.soma_bias = None
                self.seq_sym = None
                self.to_graph = nn.Linear(seq_input_dim, n_sens)

        self.head = nn.Sequential(
            nn.LayerNorm(n_out),
            nn.Linear(n_out, 96),
            nn.GELU(),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        w = self.graph_weight * self.norm_mask
        b = x.shape[0]
        if self.mode == "vision":
            on = F.relu(self.on_conv(x))
            off = F.relu(-self.off_conv(x))
            hi = self.spatial_fuse(torch.cat([on, off], dim=1)).mean(dim=(-2, -1))
            lo = self.low_freq(x).mean(dim=(-2, -1))
            u_s = self.to_graph(torch.cat([hi, lo], dim=-1))
            u = torch.zeros((b, self.num_nodes), dtype=x.dtype, device=x.device)
            u[:, self.sens_idx] = u_s
            h = torch.zeros_like(u)
            for _ in range(4):
                h = 0.5 * h + 0.5 * F.gelu(u + F.linear(h, w))
            return self.head(h[:, self.out_idx])

        if x.dim() == 2:
            x = x.unsqueeze(1)
        t = x.shape[1]
        h = torch.zeros((b, self.num_nodes), dtype=x.dtype, device=x.device)
        states = []
        for step in range(t):
            u = torch.zeros_like(h)
            if self._split_dim > 0 and self.soma_gain is not None and self.seq_sym is not None:
                x_rep = x[:, step, : self._split_dim].repeat_interleave(2, dim=-1)
                u[:, self.sens_idx[: self._half_sens]] = x_rep * self.soma_gain + self.soma_bias
                u[:, self.sens_idx[self._half_sens :]] = self.seq_sym(x[:, step, self._split_dim :])
            else:
                u[:, self.sens_idx] = self.to_graph(x[:, step, :])
            h = 0.5 * h + 0.5 * F.gelu(u + F.linear(h, w))
            if return_sequence:
                states.append(h[:, self.out_idx])
        if return_sequence:
            return self.head(torch.stack(states, dim=1))
        return self.head(h[:, self.out_idx])


class MaleCNSUnsignedRNN(nn.Module):
    """Cho, Kang & Kim (KAIST, arXiv:2610.10014, Oct 2026) Unsigned Homogeneous Connectome RNN."""

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        alpha: float = 0.50,
        recurrent_steps: int = 6,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.alpha = alpha
        self.recurrent_steps = recurrent_steps
        self.num_nodes = int(substrate.binary_adj.shape[0])

        mask = substrate.binary_adj.clone()
        in_deg = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        self.register_buffer("deg_norm", torch.rsqrt(in_deg))
        edge_post, edge_pre = torch.nonzero(mask > 0, as_tuple=True)
        self.register_buffer("edge_post", edge_post)
        self.register_buffer("edge_pre", edge_pre)

        gen = torch.Generator().manual_seed(init_seed)
        self.theta = nn.Parameter(torch.randn(int(edge_post.numel()), generator=gen))

        sens_idx = torch.where(substrate.compartment_ids == 0)[0]
        out_idx = torch.where(substrate.compartment_ids == 3)[0]
        self.register_buffer("sens_idx", sens_idx)
        self.register_buffer("out_idx", out_idx)
        n_sens = int(sens_idx.numel())

        if mode == "vision":
            self.stem = _StandardConvStem(in_channels, n_sens)
            self._split_dim = 0
            self._half_sens = 0
            self.soma_gain = None
            self.soma_bias = None
        else:
            self.stem = None
            if seq_input_dim == 56 and n_sens >= 48:
                self._split_dim = 24
                self._half_sens = 48
                self.soma_gain = nn.Parameter(torch.ones(48, dtype=torch.float32))
                self.soma_bias = nn.Parameter(torch.zeros(48, dtype=torch.float32))
                self.seq_sens = None
                self.seq_sym = nn.Linear(seq_input_dim - 24, n_sens - 48)
                self.seq_in = None
            elif seq_input_dim == 56 and n_sens >= 8:
                self._split_dim = 24
                self._half_sens = n_sens // 2
                self.soma_gain = None
                self.soma_bias = None
                self.seq_sens = nn.Linear(24, self._half_sens)
                self.seq_sym = nn.Linear(seq_input_dim - 24, n_sens - self._half_sens)
                self.seq_in = None
            else:
                self._split_dim = 0
                self._half_sens = 0
                self.soma_gain = None
                self.soma_bias = None
                self.seq_in = nn.Linear(seq_input_dim, n_sens)
                self.seq_sens = None
                self.seq_sym = None

        self.readout = nn.Linear(int(out_idx.numel()), num_classes)

    def _weight(self) -> torch.Tensor:
        w = torch.zeros((self.num_nodes, self.num_nodes), dtype=self.theta.dtype, device=self.theta.device)
        w.index_put_((self.edge_post, self.edge_pre), self.theta)
        return w * self.deg_norm

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        w = self._weight()
        b = x.shape[0]
        h = torch.zeros((b, self.num_nodes), dtype=x.dtype, device=x.device)

        if self.mode == "vision":
            s = self.stem(x)
            u = torch.zeros_like(h)
            u[:, self.sens_idx] = s
            for _ in range(self.recurrent_steps):
                h = (1.0 - self.alpha) * h + self.alpha * torch.tanh(u + F.linear(h, w))
            return self.readout(h[:, self.out_idx])

        if x.dim() == 2:
            x = x.unsqueeze(1)
        h_acc = torch.zeros_like(h)
        t_len = x.shape[1]
        out_seq = []
        for step in range(t_len):
            u = torch.zeros_like(h)
            if self._split_dim > 0 and self.soma_gain is not None and self.seq_sym is not None:
                x_rep = x[:, step, : self._split_dim].repeat_interleave(2, dim=-1)
                u[:, self.sens_idx[: self._half_sens]] = x_rep * self.soma_gain + self.soma_bias
                u[:, self.sens_idx[self._half_sens :]] = self.seq_sym(x[:, step, self._split_dim :])
            elif self._split_dim > 0 and self.seq_sens is not None and self.seq_sym is not None:
                u[:, self.sens_idx[: self._half_sens]] = self.seq_sens(x[:, step, : self._split_dim])
                u[:, self.sens_idx[self._half_sens :]] = self.seq_sym(x[:, step, self._split_dim :])
            else:
                u[:, self.sens_idx] = self.seq_in(x[:, step, :])
            h = (1.0 - self.alpha) * h + self.alpha * torch.tanh(u + F.linear(h, w))
            if return_sequence:
                out_seq.append(h[:, self.out_idx])
            if step >= max(0, t_len - 4):
                h_acc = h_acc + h
        if return_sequence:
            return self.readout(torch.stack(out_seq, dim=1))
        h_final = h_acc / float(min(4, t_len))
        return self.readout(h_final[:, self.out_idx])


class FlyGMGraphNet(nn.Module):
    """Jin et al. (arXiv:2602.17997, Jun 2026) FlyGM whole-brain connectomic message-passing GNN."""

    def __init__(
        self,
        substrate: ConnectomeSubstrate,
        mode: str = "vision",
        in_channels: int = 3,
        seq_input_dim: int = 96,
        num_classes: int = 10,
        hidden_dim: int = 8,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.num_nodes = int(substrate.binary_adj.shape[0])
        self.hidden_dim = hidden_dim

        mask = substrate.binary_adj.clone()
        deg = torch.clamp(mask.sum(dim=1, keepdim=True), min=1.0)
        self.register_buffer("adj_norm", mask / deg)

        sens_idx = torch.where(substrate.compartment_ids == 0)[0]
        out_idx = torch.where(substrate.compartment_ids == 3)[0]
        self.register_buffer("sens_idx", sens_idx)
        self.register_buffer("out_idx", out_idx)
        n_sens = int(sens_idx.numel())

        if mode == "vision":
            self.stem = _StandardConvStem(in_channels, n_sens * 4)
            self.in_proj = nn.Linear(4, hidden_dim)
            self._split_dim = 0
            self._half_sens = 0
            self.soma_proj = None
            self.sym_proj = None
            self.seq_in = None
        else:
            self.stem = None
            self.in_proj = None
            if seq_input_dim == 56 and n_sens >= 48:
                self._split_dim = 24
                self._half_sens = 48
                self.soma_proj = nn.Linear(1, hidden_dim)
                self.sym_proj = nn.Linear(seq_input_dim - 24, (n_sens - 48) * hidden_dim)
                self.seq_in = None
            else:
                self._split_dim = 0
                self._half_sens = 0
                self.soma_proj = None
                self.sym_proj = None
                self.seq_in = nn.Linear(seq_input_dim, n_sens * hidden_dim)

        self.msg_lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.upd_lin = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.head = nn.Linear(int(out_idx.numel()) * hidden_dim, num_classes)

    def _gated_step_node_major(self, h_nbd: torch.Tensor) -> torch.Tensor:
        n, b, d = h_nbd.shape
        hm = self.msg_lin(h_nbd).view(n, b * d)
        msg = torch.mm(self.adj_norm, hm).view(n, b, d)
        w_m = self.upd_lin.weight[:, :d]
        w_h = self.upd_lin.weight[:, d:]
        gates = F.linear(msg, w_m, self.upd_lin.bias) + F.linear(h_nbd, w_h)
        z_raw, c_raw = gates.chunk(2, dim=-1)
        z = torch.sigmoid(z_raw)
        return (1.0 - z) * h_nbd + z * torch.tanh(c_raw)

    def forward(self, x: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
        b = x.shape[0]

        if self.mode == "vision":
            h_nbd = torch.zeros((self.num_nodes, b, self.hidden_dim), dtype=x.dtype, device=x.device)
            s = self.stem(x).view(b, int(self.sens_idx.numel()), 4)
            s_emb = self.in_proj(s).transpose(0, 1).contiguous()
            for _ in range(3):
                h_in = h_nbd.clone()
                h_in[self.sens_idx] = h_in[self.sens_idx] + s_emb
                h_nbd = self._gated_step_node_major(h_in)
            out_flat = h_nbd[self.out_idx].transpose(0, 1).reshape(b, -1)
            return self.head(out_flat)

        if x.dim() == 2:
            x = x.unsqueeze(1)
        t_len = x.shape[1]
        seq_outs = []
        n_sens = int(self.sens_idx.numel())
        contig_sens = bool(n_sens > 0 and int(self.sens_idx[0].item()) == 0 and int(self.sens_idx[-1].item()) == n_sens - 1)
        contig_out = bool(
            self.out_idx.numel() > 0
            and int(self.out_idx[-1].item()) == self.num_nodes - 1
            and int(self.out_idx[0].item()) == self.num_nodes - int(self.out_idx.numel())
        )
        out_start = self.num_nodes - int(self.out_idx.numel())

        h_nbd = torch.zeros((self.num_nodes, b, self.hidden_dim), dtype=x.dtype, device=x.device)
        if self._split_dim == 0 or self.soma_proj is None or self.sym_proj is None:
            # [B, T, n_sens, D] -> [T, n_sens, B, D]
            s_all = self.seq_in(x).view(b, t_len, n_sens, self.hidden_dim).permute(1, 2, 0, 3).contiguous()
        else:
            s_all = None

        for step in range(t_len):
            if s_all is not None:
                s_emb = s_all[step]  # [n_sens, B, D]
                if contig_sens:
                    h_in = torch.cat([h_nbd[:n_sens] + s_emb, h_nbd[n_sens:]], dim=0)
                else:
                    h_in = h_nbd.clone()
                    h_in[self.sens_idx] = h_in[self.sens_idx] + s_emb
            else:
                h_in = h_nbd.clone()
                x_rep = x[:, step, : self._split_dim].repeat_interleave(2, dim=-1).unsqueeze(-1)
                h_in[self.sens_idx[: self._half_sens]] = h_in[self.sens_idx[: self._half_sens]] + self.soma_proj(x_rep).transpose(0, 1)
                w_emb = self.sym_proj(x[:, step, self._split_dim :]).view(b, n_sens - self._half_sens, self.hidden_dim).transpose(0, 1)
                h_in[self.sens_idx[self._half_sens :]] = h_in[self.sens_idx[self._half_sens :]] + w_emb
            h_nbd = self._gated_step_node_major(h_in)
            if return_sequence:
                o_s = h_nbd[out_start:] if contig_out else h_nbd[self.out_idx]
                seq_outs.append(o_s.transpose(0, 1).reshape(b, -1))
        if return_sequence:
            return self.head(torch.stack(seq_outs, dim=1))
        out_s = h_nbd[out_start:] if contig_out else h_nbd[self.out_idx]
        return self.head(out_s.transpose(0, 1).reshape(b, -1))
