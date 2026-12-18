#!/usr/bin/env python3
"""FastAPI live PyTorch inference & virtual neurogenetics server for FLIGHT.

Loads compiled FlyWire v783 + FlyVis connectome substrates and trained checkpoints
(`e1_seed0_FLIGHT.pt`, `e1_seed0_ConnectomeX.pt`, `e5_seed0_FLIGHT.pt`) to execute
real-time forward passes, procedural CIFAR-10-C OOD corruptions, and zero-retraining
virtual neurogenetic lesions (`Silence APL`, `Silence DAN`, `KC/CX ablation`, `0-60% dropout`).
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image
import torch
import torchvision
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flight.benchmarks.grounded_reasoning import (
    build_grounded_flycomp_benchmark,
    evaluate_grounded_flycomp,
)
from flight.benchmarks.vision_ood import CIFAR10_MEAN, CIFAR10_STD, CORRUPTION_REGISTRY
from flight.modules.dynamics import LesionConfig
from flight.modules.flight_net import FLIGHTNetwork
from scripts.run_all_experiments import build_substrates, make_model_factories

app = FastAPI(
    title="FLIGHT: Fly-Connectome Inhibition-Gated Heterogeneous Timescale Networks API",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CIFAR10_CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class LesionQuery(BaseModel):
    sample_idx: int = Field(default=12, ge=0, le=999)
    corruption: str = Field(default="shot_noise")
    severity: int = Field(default=4, ge=1, le=5)
    silence_apl: bool = False
    silence_dan: bool = False
    ablate_kc_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    ablate_cx_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    random_neuron_drop: float = Field(default=0.0, ge=0.0, le=0.8)
    lesion_seed: int = 11


class _RuntimeState:
    def __init__(self) -> None:
        self.loaded = False
        self.device = torch.device("cpu")
        self.optic = None
        self.wb = None
        self.anat_sub = None
        self.flight_vis = None
        self.flight_fc = None
        self.fc_data = None
        self.cx_vis = None
        self.c10_test = None
        self.results_cache: Dict[str, dict] = {}

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        res_dir = ROOT / "results"
        for p in sorted(res_dir.glob("*.json")):
            self.results_cache[p.stem] = json.loads(p.read_text())

        optic, wb, anat_sub, er_sub, sign_shuf_sub, rewire_subs = build_substrates(ROOT / "data" / "connectome")
        self.optic = optic
        self.wb = wb
        self.anat_sub = anat_sub

        vis_facs = make_model_factories(
            optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub, mode="vision", num_classes=10
        )
        self.flight_vis = vis_facs["FLIGHT"](42).to(self.device).eval()
        self.cx_vis = vis_facs["ConnectomeX"](42).to(self.device).eval()

        fl_ckpt = res_dir / "checkpoints" / "e1_seed0_FLIGHT.pt"
        cx_ckpt = res_dir / "checkpoints" / "e1_seed0_ConnectomeX.pt"
        fc_ckpt = res_dir / "checkpoints" / "e5_seed0_FLIGHT.pt"
        if fl_ckpt.exists():
            self.flight_vis.load_state_dict(torch.load(fl_ckpt, map_location=self.device, weights_only=True))
        if cx_ckpt.exists():
            self.cx_vis.load_state_dict(torch.load(cx_ckpt, map_location=self.device, weights_only=True))

        self.fc_data = build_grounded_flycomp_benchmark(seed=2027)
        self.flight_fc = FLIGHTNetwork(
            anat_sub,
            optic=optic,
            mode="sequence",
            seq_input_dim=int(self.fc_data["seq_input_dim"]),
            num_classes=int(self.fc_data["vocab_size"]),
            init_seed=42,
        ).to(self.device).eval()
        if fc_ckpt.exists():
            self.flight_fc.load_state_dict(torch.load(fc_ckpt, map_location=self.device, weights_only=True))

        c10_dir = ROOT / "data" / "datasets" / "cifar10"
        try:
            self.c10_test = torchvision.datasets.CIFAR10(
                root=str(c10_dir), train=False, download=not (c10_dir / "cifar-10-batches-py").exists()
            )
        except Exception:
            self.c10_test = None
        self.loaded = True


STATE = _RuntimeState()


def _arr_to_b64_png(arr01_hwc: np.ndarray) -> str:
    arr_u8 = np.clip(np.round(arr01_hwc * 255.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr_u8).resize((128, 128), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = ROOT / "docs" / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse("<h1>FLIGHT Live API Server Ready</h1><p>Visit <code>/api/health</code>.</p>")


@app.get("/api/health")
def health() -> dict:
    STATE.ensure_loaded()
    return {
        "status": "ok",
        "framework": "FLIGHT",
        "compiled_nodes": int(STATE.anat_sub.binary_adj.shape[0]),
        "compiled_directed_edges": int((STATE.anat_sub.binary_adj > 0).sum().item()),
        "flight_trainable_params": int(STATE.flight_vis.count_trainable_parameters()),
        "available_corruptions": ["clean"] + list(CORRUPTION_REGISTRY.keys()),
    }


@app.get("/api/connectome")
def connectome_overview() -> dict:
    STATE.ensure_loaded()
    wb = STATE.wb
    alphas = STATE.flight_vis.hmtd.get_alpha().detach().cpu().numpy()
    nodes: List[dict] = []
    in_deg = wb.binary_adj.sum(axis=1)
    out_deg = wb.binary_adj.sum(axis=0)
    for i in range(len(wb.node_names)):
        nodes.append({
            "id": i,
            "name": wb.node_names[i],
            "compartment": int(wb.compartment_ids[i]),
            "neurotransmitter": wb.neurotransmitters[i],
            "dale_sign": int(wb.dale_signs[i]),
            "is_glutamatergic": bool(wb.is_glutamatergic[i]),
            "neuron_count": int(wb.neuron_counts[i]),
            "in_degree": int(in_deg[i]),
            "out_degree": int(out_deg[i]),
            "learned_alpha": round(float(alphas[i]), 4),
        })
    return {
        "structural_diagnostics": STATE.results_cache.get("connectome_structural_diagnostics", {}),
        "e8_diagnostics": STATE.results_cache.get("e8_theory_lesions_diagnostics", {}),
        "e5_dhiman_21_graph": STATE.results_cache.get("e5_grounded_reasoning", {}).get(
            "twenty_rewire_ensemble_dhiman_test", {}
        ),
        "nodes": nodes,
    }


@app.post("/api/lesion")
def run_live_lesion(q: LesionQuery) -> dict:
    STATE.ensure_loaded()
    if STATE.c10_test is not None:
        pil_im, y_true = STATE.c10_test[q.sample_idx]
        clean_hwc = np.asarray(pil_im, dtype=np.float32) / 255.0
    else:
        rng_fb = np.random.default_rng(q.sample_idx)
        clean_hwc = rng_fb.uniform(0.15, 0.85, size=(32, 32, 3)).astype(np.float32)
        y_true = int(q.sample_idx % 10)

    if q.corruption != "clean" and q.corruption in CORRUPTION_REGISTRY:
        chw = clean_hwc.transpose(2, 0, 1)[None, ...]
        corrupted_hwc = CORRUPTION_REGISTRY[q.corruption](
            chw, q.severity, np.random.default_rng(1000 + q.sample_idx)
        )[0].transpose(1, 2, 0)
        corrupted_hwc = np.clip(corrupted_hwc, 0.0, 1.0)
    else:
        corrupted_hwc = clean_hwc

    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)
    x = (torch.from_numpy(corrupted_hwc).permute(2, 0, 1).unsqueeze(0).float() - mean_t) / std_t

    lesion = LesionConfig(
        silence_apl=q.silence_apl,
        ablate_kc_fraction=q.ablate_kc_fraction,
        ablate_cx_fraction=q.ablate_cx_fraction,
        silence_dan=q.silence_dan,
        random_neuron_drop=q.random_neuron_drop,
        seed=q.lesion_seed,
    )

    class _LesionWrapped(torch.nn.Module):
        def __init__(self, inner: FLIGHTNetwork, lc: Optional[LesionConfig]) -> None:
            super().__init__()
            self.inner = inner
            self.lc = lc

        def forward(self, x_in: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
            return self.inner(x_in, lesion=self.lc, return_sequence=return_sequence)

    with torch.no_grad():
        logits_intact, diag_intact = STATE.flight_vis(x, lesion=None, return_diagnostics=True)
        logits_lesion, diag_lesion = STATE.flight_vis(x, lesion=lesion, return_diagnostics=True)
        logits_cx = STATE.cx_vis(x)

        p_intact = torch.softmax(logits_intact, dim=-1)[0].cpu().numpy()
        p_lesion = torch.softmax(logits_lesion, dim=-1)[0].cpu().numpy()
        p_cx = torch.softmax(logits_cx, dim=-1)[0].cpu().numpy()

        fc_sub = STATE.fc_data["test_groups"][:48]
        bos_id = int(STATE.fc_data["bos_id"])
        fc_intact = evaluate_grounded_flycomp(
            _LesionWrapped(STATE.flight_fc, None), fc_sub, STATE.fc_data["codebook"], STATE.device, bos_id=bos_id
        )
        fc_lesioned = evaluate_grounded_flycomp(
            _LesionWrapped(STATE.flight_fc, lesion), fc_sub, STATE.fc_data["codebook"], STATE.device, bos_id=bos_id
        )

    def _comp_energy(diag: dict) -> dict:
        return {
            "optic_vpn_rms": round(float(diag["ol_eff"].pow(2).mean().sqrt().item()), 4),
            "central_complex_rms": round(float(diag["cx_state"].pow(2).mean().sqrt().item()), 4),
            "mushroom_body_kc_rms": round(float(diag["mb_state"].pow(2).mean().sqrt().item()), 4),
            "descending_out_rms": round(float(diag["out_state"].pow(2).mean().sqrt().item()), 4),
            "mbon_readout_rms": round(float(diag["mbon_act"].pow(2).mean().sqrt().item()), 4),
            "dan_surprise_rms": round(float(diag["dan_signal"].pow(2).mean().sqrt().item()), 4),
            "mb_sparsity_pct": round(float(diag["mb_sparsity"].item() * 100.0), 2),
            "active_population_pct": round(float(diag["overall_active_fraction"].item() * 100.0), 2),
        }

    top_intact = int(np.argmax(p_intact))
    top_lesion = int(np.argmax(p_lesion))
    top_cx = int(np.argmax(p_cx))

    e8 = STATE.results_cache.get("e8_theory_lesions_diagnostics", {})
    return {
        "sample_idx": q.sample_idx,
        "ground_truth": CIFAR10_CLASSES[y_true],
        "corruption": q.corruption,
        "severity": q.severity,
        "image_png_b64": _arr_to_b64_png(corrupted_hwc),
        "flight_intact": {
            "pred_class": CIFAR10_CLASSES[top_intact],
            "confidence_pct": round(float(p_intact[top_intact] * 100.0), 2),
            "probs": {CIFAR10_CLASSES[i]: round(float(p_intact[i] * 100.0), 2) for i in range(10)},
            "compartments": _comp_energy(diag_intact),
            "live_flycomp_4ineq_acc": round(float(fc_intact["strict_4ineq_paired_acc"]), 2),
        },
        "flight_lesioned": {
            "pred_class": CIFAR10_CLASSES[top_lesion],
            "confidence_pct": round(float(p_lesion[top_lesion] * 100.0), 2),
            "probs": {CIFAR10_CLASSES[i]: round(float(p_lesion[i] * 100.0), 2) for i in range(10)},
            "compartments": _comp_energy(diag_lesion),
            "live_flycomp_4ineq_acc": round(float(fc_lesioned["strict_4ineq_paired_acc"]), 2),
        },
        "connectomex_baseline": {
            "pred_class": CIFAR10_CLASSES[top_cx],
            "confidence_pct": round(float(p_cx[top_cx] * 100.0), 2),
        },
        "verified_suite_lesion_table": e8.get("virtual_neurogenetics_lesions", {}),
    }
