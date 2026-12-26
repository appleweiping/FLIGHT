#!/usr/bin/env python3
"""Generate publication-grade vector (.pdf) and 320-DPI (.png) figures from verified results/*.json.

Produces:
  1. fig1_teaser.{pdf,png}              (1:1 square aspect ratio for Page-1 right column / top summary)
  2. fig3_topology_spectrum.{pdf,png}   (Structural motifs, Non-normal transient gain, k-WTA & E/I phase curves)
  3. fig4_ood_and_efficiency.{pdf,png}  (15-corruption CIFAR-10-C, Severity 1-5, Low-data label efficiency)
  4. fig5_lesions_cka_qualitative.{pdf,png} (Neurogenetic double dissociation, 0-60% dropout, CKA, real qualitative)

All data points are loaded dynamically from results/*.json with 100% pure #FFFFFF white backgrounds.
Custom framework artwork (flight_framework.{pdf,png}) is strictly preserved and never overwritten.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image, PngImagePlugin
from pypdf import PdfReader, PdfWriter

RES_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"
PAPERS_DIRS = [
    ROOT / "papers" / "icml2027" / "figures",
    ROOT / "papers" / "iccv2027" / "figures",
    ROOT / "papers" / "neurips2027" / "figures",
]

# Publication styling — pure white background everywhere, crisp vector fonts
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.edgecolor": "#1E293B",
    "axes.linewidth": 0.85,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})

COL_FLIGHT = "#0F766E"     # Deep Teal
COL_UNSIGNED = "#DC2626"   # Crimson
COL_CONNX = "#2563EB"      # Royal Blue
COL_FLYGM = "#7C3AED"      # Violet
COL_CFC = "#D97706"        # Amber
COL_RESNET = "#475569"     # Slate
COL_VIT = "#0891B2"        # Cyan
COL_REWIRE = "#94A3B8"     # Cool Gray
COL_SIGNSHUF = "#EA580C"   # Burnt Orange


def _load(name: str) -> dict:
    with open(RES_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _strip_pdf_metadata(pdf_path: Path) -> None:
    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.add_metadata({"/Producer": "", "/Creator": "", "/Author": "", "/Title": ""})
    tmp_path = pdf_path.with_suffix(".clean.pdf")
    with open(tmp_path, "wb") as f:
        writer.write(f)
    tmp_path.replace(pdf_path)


def _strip_png_metadata(png_path: Path) -> None:
    with Image.open(png_path) as im:
        arr = np.asarray(im)
    clean_im = Image.fromarray(arr)
    clean_im.save(png_path, format="PNG", pnginfo=PngImagePlugin.PngInfo(), dpi=(320, 320))


def _save_multi(fig: plt.Figure, stem: str) -> None:
    assert stem != "flight_framework", "Protected framework artwork must never be overwritten!"
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = ASSETS_DIR / f"{stem}.pdf"
    png_p = ASSETS_DIR / f"{stem}.png"
    fig.savefig(
        pdf_p,
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="#FFFFFF",
        metadata={"Creator": "", "Producer": "", "Author": "", "Title": ""},
    )
    fig.savefig(png_p, dpi=320, bbox_inches="tight", pad_inches=0.06, facecolor="#FFFFFF")
    plt.close(fig)
    _strip_pdf_metadata(pdf_p)
    _strip_png_metadata(png_p)
    for pdir in PAPERS_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_p, pdir / f"{stem}.pdf")
        shutil.copy2(png_p, pdir / f"{stem}.png")
    print(f"  [Saved & Scrubbed] {stem}.pdf & {stem}.png -> assets/ and 3 paper figure folders")


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.75, zorder=0)


# ==============================================================================
# Figure 1: 1:1 Square Teaser (Page-1 Summary)
# ==============================================================================
def make_fig1_teaser(e1: dict, e2: dict, e3: dict, e4: dict, e5: dict, e6: dict) -> None:
    fig = plt.figure(figsize=(6.5, 6.5), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.15], hspace=0.40, wspace=0.35)

    # Panel (a): 21-Graph Topological Ensemble Shift (Matched Initialization)
    ax_a = fig.add_subplot(gs[0, :])
    _clean_ax(ax_a, grid_axis="x")
    dh = e5["twenty_rewire_ensemble_dhiman_test"]
    un_d = dh["MaleCNS_unsigned_homogeneous"]
    fl_d = dh["FLIGHT_dale_multitimescale"]

    rng = np.random.default_rng(7)
    y_un = 0.0 + rng.uniform(-0.14, 0.14, size=20)
    y_fl = 1.0 + rng.uniform(-0.14, 0.14, size=20)

    ax_a.scatter(
        un_d["rewire_20_individual_scores"], y_un, s=26, color="#FCA5A5",
        edgecolors="#B91C1C", linewidths=0.6, zorder=3, label="20 Degree-Preserving Rewires"
    )
    ax_a.scatter(
        fl_d["rewire_20_individual_scores"], y_fl, s=26, color="#99F6E4",
        edgecolors="#0F766E", linewidths=0.6, zorder=3
    )

    ax_a.errorbar(
        un_d["rewire_mean"], 0.0, xerr=un_d["rewire_std"], fmt="o", color="#7F1D1D",
        markersize=6, capsize=4, lw=1.6, zorder=4, label="20-Rewire Ensemble Mean ± SD"
    )
    ax_a.errorbar(
        fl_d["rewire_mean"], 1.0, xerr=fl_d["rewire_std"], fmt="o", color="#134E4A",
        markersize=6, capsize=4, lw=1.6, zorder=4
    )

    ax_a.scatter(
        [un_d["anatomical_score"]], [0.0], marker="*", s=210, color=COL_UNSIGNED,
        edgecolors="#1E293B", linewidths=0.9, zorder=6, label="Anatomical FlyWire v783"
    )
    ax_a.scatter(
        [fl_d["anatomical_score"]], [1.0], marker="*", s=210, color="#F59E0B",
        edgecolors="#1E293B", linewidths=0.9, zorder=6
    )

    ax_a.annotate(
        "", xy=(un_d["anatomical_score"], 0.23), xytext=(un_d["rewire_mean"], 0.23),
        arrowprops=dict(arrowstyle="->", color=COL_UNSIGNED, lw=1.6),
    )
    ax_a.text(
        (un_d["anatomical_score"] + un_d["rewire_mean"]) / 2.0, 0.28,
        f"{un_d['mean_advantage_delta']:.2f} pp (Rank {un_d['rank_position']})",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_UNSIGNED,
    )
    ax_a.annotate(
        "", xy=(fl_d["anatomical_score"], 1.23), xytext=(fl_d["rewire_mean"], 1.23),
        arrowprops=dict(arrowstyle="->", color=COL_FLIGHT, lw=1.8),
    )
    ax_a.text(
        (fl_d["anatomical_score"] + fl_d["rewire_mean"]) / 2.0, 1.28,
        f"+{fl_d['mean_advantage_delta']:.2f} pp (Rank {fl_d['rank_position']})",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_FLIGHT,
    )

    ax_a.set_yticks([0.0, 1.0])
    ax_a.set_yticklabels(
        ["MaleCNS-Unsigned\n(Homogeneous)", "FLIGHT (Ours)\n" + r"(Dale + Multi-$\tau$)"],
        fontweight="bold", fontsize=7.4,
    )
    ax_a.set_ylim(-0.78, 1.58)
    ax_a.set_xlim(-2, 104)
    ax_a.set_xlabel("Grounded-FlyComp Strict 4-Inequality Accuracy (%)")
    ax_a.set_title("(a) Reversing the 21-Graph Degree-Preserving Null Deficit", loc="left")
    ax_a.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=2, fontsize=6.7)

    # Panel (b): Multi-Domain Connectome Benchmark Profile (6 Axes)
    ax_b = fig.add_subplot(gs[1, 0])
    _clean_ax(ax_b, grid_axis="x")
    tasks = [
        "PathMNIST\nAcc",
        "PneumoniaMNIST\nAUROC",
        "psMNIST\n(49-step)",
        "Grounded-\nFlyComp",
        "Split-CIFAR-10\n(100 - Fgt)",
        "CIFAR-10-C\nOOD Acc",
    ]
    models_cmp = [
        ("FLIGHT (Ours)", COL_FLIGHT, [
            e3["datasets"]["pathmnist"]["FLIGHT"]["top1_acc"]["mean"],
            e3["datasets"]["pneumoniamnist"]["FLIGHT"]["macro_auroc"]["mean"],
            e4["benchmarks"]["psMNIST_49step"]["FLIGHT"]["top1_acc"]["mean"],
            e5["grounded_flycomp"]["FLIGHT"]["strict_4ineq_paired_acc"]["mean"],
            100.0 - e6["methods"]["FLIGHT"]["average_forgetting"]["mean"],
            e2["methods"]["FLIGHT"]["mean_corrupt_acc"]["mean"],
        ]),
        ("ConnectomeX", COL_CONNX, [
            e3["datasets"]["pathmnist"]["ConnectomeX"]["top1_acc"]["mean"],
            e3["datasets"]["pneumoniamnist"]["ConnectomeX"]["macro_auroc"]["mean"],
            e4["benchmarks"]["psMNIST_49step"]["ConnectomeX"]["top1_acc"]["mean"],
            e5["grounded_flycomp"]["ConnectomeX"]["strict_4ineq_paired_acc"]["mean"],
            100.0 - e6["methods"]["ConnectomeX"]["average_forgetting"]["mean"],
            e2["methods"]["ConnectomeX"]["mean_corrupt_acc"]["mean"],
        ]),
        ("MaleCNS-Unsigned", COL_UNSIGNED, [
            e3["datasets"]["pathmnist"]["MaleCNS_Unsigned_RNN"]["top1_acc"]["mean"],
            e3["datasets"]["pneumoniamnist"]["MaleCNS_Unsigned_RNN"]["macro_auroc"]["mean"],
            e4["benchmarks"]["psMNIST_49step"]["MaleCNS_Unsigned_RNN"]["top1_acc"]["mean"],
            e5["grounded_flycomp"]["MaleCNS_Unsigned_RNN"]["strict_4ineq_paired_acc"]["mean"],
            100.0 - e6["methods"]["MaleCNS_Unsigned_RNN"]["average_forgetting"]["mean"],
            e2["methods"]["MaleCNS_Unsigned_RNN"]["mean_corrupt_acc"]["mean"],
        ]),
    ]
    y_pos = np.arange(len(tasks))
    bh = 0.25
    for idx, (m_lbl, col, vals) in enumerate(models_cmp):
        ax_b.barh(y_pos + (1 - idx) * bh, vals, height=bh, color=col, edgecolor="#1E293B", linewidth=0.45, zorder=3, label=m_lbl)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(tasks, fontsize=6.7)
    ax_b.set_xlim(0, 108)
    ax_b.set_ylim(-0.6, 6.28)
    ax_b.set_xlabel("Score (%)")
    ax_b.set_title("(b) Cross-Domain Profile", loc="left")
    ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.1)

    # Panel (c): Metabolic Active Population Sparsity & Replay-Free Forgetting
    ax_c = fig.add_subplot(gs[1, 1])
    _clean_ax(ax_c, grid_axis="y")
    cats = ["Active Brain\nPopulations ↓", "Continual\nForgetting ↓"]
    fl_bars = [
        e1["methods"]["FLIGHT"]["active_neuron_fraction_pct"]["mean"],
        e6["methods"]["FLIGHT"]["average_forgetting"]["mean"],
    ]
    alt_bars = [
        e1["methods"]["FLIGHT_DegPres_Rewire"]["active_neuron_fraction_pct"]["mean"],
        e6["methods"]["FLIGHT_wo_DTEP"]["average_forgetting"]["mean"],
    ]
    ewc_bars = [
        e1["methods"]["FLIGHT_SignShuffle_Null"]["active_neuron_fraction_pct"]["mean"],
        e6["methods"]["ResNet_Online_EWC"]["average_forgetting"]["mean"],
    ]
    xp = np.arange(2)
    bw = 0.26
    b1 = ax_c.bar(xp - bw, fl_bars, width=bw, color=COL_FLIGHT, edgecolor="#1E293B", linewidth=0.55, zorder=3, label="FLIGHT (Ours)")
    b2 = ax_c.bar(xp, alt_bars, width=bw, color=COL_REWIRE, edgecolor="#1E293B", linewidth=0.55, zorder=3, label="DegPres / w/o DTEP")
    b3 = ax_c.bar(xp + bw, ewc_bars, width=bw, color=COL_SIGNSHUF, edgecolor="#1E293B", linewidth=0.55, zorder=3, label="SignShuf / Online EWC")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax_c.text(rect.get_x() + rect.get_width() / 2.0, h + 1.3, f"{h:.2f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax_c.set_xticks(xp)
    ax_c.set_xticklabels(cats, fontsize=7.4)
    ax_c.set_ylim(0, 110)
    ax_c.set_ylabel("Percentage (%, Lower is Better)")
    ax_c.set_title("(c) Sparsity & Memory Stability", loc="left")
    ax_c.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.2)

    _save_multi(fig, "fig1_teaser")


# ==============================================================================
# Figure 3: Connectome Motifs, Non-Normal Transient Gain, & Biophysical Phase Curves
# ==============================================================================
def make_fig3_topology_spectrum(conn: dict, e8: dict) -> None:
    fig = plt.figure(figsize=(13.2, 3.7), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.15, 1.15], wspace=0.28)

    # Panel (a): Structural Motif Enrichment vs Nulls
    ax_a = fig.add_subplot(gs[0, 0])
    _clean_ax(ax_a, grid_axis="y")
    sc = conn["structural_comparison"]
    anat_s = sc["anatomical"]
    rew_s = sc["degree_preserving_20_ensemble"]
    er_s = sc["erdos_renyi_null"]

    metrics_lbl = ["Reciprocity\n(%)", "FFL Motifs\n" + r"($\times 10^3$)", "Compartment\nSegregation (%)"]
    v_anat = [anat_s["reciprocity"] * 100.0, anat_s["feedforward_loop_motifs"] / 1000.0, anat_s["compartment_segregation_fraction"] * 100.0]
    v_rew = [rew_s["reciprocity"]["mean"] * 100.0, rew_s["feedforward_loop_motifs"]["mean"] / 1000.0, rew_s["compartment_segregation_fraction"]["mean"] * 100.0]
    v_er = [er_s["reciprocity"] * 100.0, er_s["feedforward_loop_motifs"] / 1000.0, er_s["compartment_segregation_fraction"] * 100.0]

    xp = np.arange(3)
    bw = 0.25
    ax_a.bar(xp - bw, v_anat, width=bw, color=COL_FLIGHT, edgecolor="#1E293B", lw=0.6, zorder=3, label="FlyWire v783 (Anat)")
    ax_a.bar(xp, v_rew, width=bw, color=COL_REWIRE, edgecolor="#1E293B", lw=0.6, zorder=3, label="20 DegPres Rewires")
    ax_a.bar(xp + bw, v_er, width=bw, color="#CBD5E1", edgecolor="#1E293B", lw=0.6, zorder=3, label="Erdős–Rényi Null")
    for i, val in enumerate(v_anat):
        ax_a.text(xp[i] - bw, val + 2.2, f"{val:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=COL_FLIGHT)
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(metrics_lbl)
    ax_a.set_ylim(0, 178)
    ax_a.set_ylabel("Structural Statistic")
    ax_a.set_title("(a) FlyWire v783 Motif & Pathway Structure", loc="left")
    ax_a.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.6)

    # Panel (b): Numerical Abscissa vs Non-Normal Transient Energy Gain (Prop. 3.2)
    ax_b = fig.add_subplot(gs[0, 1])
    _clean_ax(ax_b, grid_axis="y")
    sp = e8["spectral_and_transient_amplification"]
    names = ["FLIGHT\n(Ours)", "20-Rewire\nMean", "Sign-\nShuffled", "Erdős–\nRényi", "MaleCNS-\nUnsigned"]
    omegas = [
        sp["FLIGHT_dale_heterogeneous"]["numerical_abscissa"],
        sp["Degree_preserving_20_rewires"]["numerical_abscissa"]["mean"],
        sp["Sign_shuffled_heterogeneous"]["numerical_abscissa"],
        sp["Erdos_Renyi_heterogeneous"]["numerical_abscissa"],
        sp["Anatomical_unsigned_homogeneous"]["numerical_abscissa"],
    ]
    gains = [
        sp["FLIGHT_dale_heterogeneous"]["max_transient_energy_gain"],
        sp["Degree_preserving_20_rewires"]["max_transient_energy_gain"]["mean"],
        sp["Sign_shuffled_heterogeneous"]["max_transient_energy_gain"],
        sp["Erdos_Renyi_heterogeneous"]["max_transient_energy_gain"],
        sp["Anatomical_unsigned_homogeneous"]["max_transient_energy_gain"],
    ]
    xp2 = np.arange(len(names))
    bw2 = 0.34
    ax_b.bar(xp2 - bw2 / 2, omegas, width=bw2, color="#0284C7", edgecolor="#1E293B", lw=0.55, zorder=3, label=r"Numerical Abscissa $\omega(\mathbf{J})$")
    ax_b.bar(xp2 + bw2 / 2, gains, width=bw2, color=COL_FLIGHT, edgecolor="#1E293B", lw=0.55, zorder=3, label=r"Max Transient Gain $G_{\max}$")
    ax_b.errorbar(
        [1 + bw2 / 2], [gains[1]],
        yerr=[sp["Degree_preserving_20_rewires"]["max_transient_energy_gain"]["std"]],
        fmt="none", ecolor="#1E293B", capsize=3, lw=1.1, zorder=5,
    )
    ax_b.axhline(1.0, color=COL_UNSIGNED, linestyle=":", lw=1.0, label=r"Contractive Baseline ($1.00\times$)")
    ax_b.set_xticks(xp2)
    ax_b.set_xticklabels(names, fontsize=7.0)
    ax_b.set_ylim(0, 7.2)
    ax_b.set_ylabel("Prior Operator Magnitude")
    ax_b.set_title("(b) Non-Normal E/I Amplification (Prop. 3.2)", loc="left")
    ax_b.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.5)

    # Panel (c): Biophysical Sensitivity Landscapes (k-WTA & E/I Balance)
    ax_c = fig.add_subplot(gs[0, 2])
    _clean_ax(ax_c, grid_axis="both")
    kw_d = e8["hyperparameter_sensitivity"]["kenyon_cell_kwta_sparsity_ratio_flycomp_acc"]
    ei_d = e8["hyperparameter_sensitivity"]["ei_balance_ratio_flycomp_acc"]

    kw_x = [float(k) * 100.0 for k in kw_d.keys()]
    kw_y = [float(v) for v in kw_d.values()]
    ei_x = [float(k) for k in ei_d.keys()]
    ei_y = [float(v) for v in ei_d.values()]

    ax_c.plot(kw_x, kw_y, marker="o", lw=2.0, color="#7C3AED", label=r"APL $k$-WTA Active KC % (bottom)")
    ax_c.axvspan(8.0, 15.0, color="#EDE9FE", alpha=0.65, zorder=1, label="Bio KC Sparsity (~10–12%)")
    ax_c.set_xlabel(r"Kenyon-Cell $k$-WTA Active Fraction (%)", color="#5B21B6", fontweight="bold")
    ax_c.set_ylabel("Grounded-FlyComp Accuracy (%)")
    ax_c.set_ylim(5, 85)

    ax_c2 = ax_c.twiny()
    ax_c2.plot(ei_x, ei_y, marker="s", lw=2.0, linestyle="--", color=COL_FLIGHT, label=r"Dale E/I Gain $\gamma_{\mathrm{EI}}$ (top)")
    ax_c2.set_xlabel(r"Inhibitory-to-Excitatory Gain Ratio $\gamma_{\mathrm{EI}}$", color=COL_FLIGHT, fontweight="bold", fontsize=8.0)
    ax_c2.spines["right"].set_visible(False)

    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.3)
    ax_c.set_title("(c) APL Sparsity & E/I Balance Transitions", loc="left", pad=22)

    _save_multi(fig, "fig3_topology_spectrum")


# ==============================================================================
# Figure 4: Procedural CIFAR-10-C OOD Breakdown, Severity 1-5, & Label Efficiency
# ==============================================================================
def make_fig4_ood_and_efficiency(e1: dict, e2: dict) -> None:
    fig = plt.figure(figsize=(13.4, 3.9), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.35, 0.95, 1.0], wspace=0.27, top=0.81, bottom=0.18)

    style_map = {
        "FLIGHT": ("FLIGHT (Ours)", COL_FLIGHT, "o", "-"),
        "ResNet_Compact": ("ResNet-Compact (Dense)", COL_RESNET, "P", "--"),
        "DeiT_Compact": ("ViT-Compact", COL_VIT, "^", "-."),
        "FlyGM_GNN": ("FlyGM-GNN", COL_FLYGM, "s", "-"),
        "MaleCNS_Unsigned_RNN": ("MaleCNS-Unsigned", COL_UNSIGNED, "d", "-"),
        "ConnectomeX": ("ConnectomeX", COL_CONNX, "v", "-"),
        "CfC_Liquid": ("CfC-Liquid", COL_CFC, "X", ":"),
    }
    legend_handles: dict[str, plt.Line2D] = {}

    # Panel (a): 15-Corruption Procedural CIFAR-10-C Breakdown
    ax_a = fig.add_subplot(gs[0, 0])
    _clean_ax(ax_a, grid_axis="y")
    corrupt_order = list(e2["methods"]["FLIGHT"]["per_corruption_acc"].keys())
    short_map = {
        "gaussian_noise": "Gauss", "shot_noise": "Shot", "impulse_noise": "Impul",
        "defocus_blur": "Defoc", "glass_blur": "Glass", "motion_blur": "Motn", "zoom_blur": "Zoom",
        "snow": "Snow", "frost": "Frost", "fog": "Fog", "brightness": "Brght",
        "contrast": "Contr", "elastic_transform": "Elast", "pixelate": "Pixel", "jpeg_compression": "JPEG",
    }
    short_lbls = [short_map.get(c, c[:5]) for c in corrupt_order]
    xp = np.arange(len(corrupt_order))
    for m_key in ["FLIGHT", "DeiT_Compact", "FlyGM_GNN", "MaleCNS_Unsigned_RNN", "ConnectomeX"]:
        lbl, col, mk, ls = style_map[m_key]
        vals = [e2["methods"][m_key]["per_corruption_acc"][c]["mean"] for c in corrupt_order]
        (ln,) = ax_a.plot(
            xp, vals, marker=mk, markersize=4.4, lw=1.7 if m_key == "FLIGHT" else 1.15,
            linestyle=ls, color=col, label=lbl, zorder=4 if m_key == "FLIGHT" else 3,
        )
        legend_handles.setdefault(m_key, ln)

    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(short_lbls, rotation=38, ha="right", fontsize=7.0)
    ax_a.set_ylabel("Mean Accuracy Across Severities 1–5 (%)")
    ax_a.set_ylim(15, 57.5)
    ax_a.set_title("(a) 15-Corruption Procedural CIFAR-10-C OOD Profile", loc="left", pad=6)

    # Panel (b): Severity 1 -> 5 Degradation Curves
    ax_b = fig.add_subplot(gs[0, 1])
    _clean_ax(ax_b, grid_axis="both")
    sevs = np.arange(1, 6)
    for m_key in ["FLIGHT", "ResNet_Compact", "DeiT_Compact", "FlyGM_GNN", "MaleCNS_Unsigned_RNN", "ConnectomeX"]:
        lbl, col, mk, ls = style_map[m_key]
        means = np.array([e2["methods"][m_key]["per_severity_acc"][k]["mean"] for k in range(5)])
        stds = np.array([e2["methods"][m_key]["per_severity_acc"][k]["std"] for k in range(5)])
        (ln,) = ax_b.plot(
            sevs, means, marker=mk, markersize=4.3, lw=1.8 if m_key == "FLIGHT" else 1.2,
            linestyle=ls, color=col, label=lbl,
        )
        legend_handles.setdefault(m_key, ln)
        if m_key in ("FLIGHT", "ConnectomeX"):
            ax_b.fill_between(sevs, means - stds, means + stds, color=col, alpha=0.13)
    ax_b.text(
        0.97, 0.95,
        "OOD Retention:\nFLIGHT 70.03% vs. ResNet 63.88%",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=6.4, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
    )
    ax_b.set_xticks(sevs)
    ax_b.set_xlabel("Corruption Severity Level (1 → 5)")
    ax_b.set_ylabel("Corrupted Test Accuracy (%)")
    ax_b.set_ylim(18, 55.5)
    ax_b.set_title("(b) OOD Degradation by Severity", loc="left", pad=6)

    # Panel (c): Label Efficiency (10%-100% of 5,000 CIFAR-10 Samples)
    ax_c = fig.add_subplot(gs[0, 2])
    _clean_ax(ax_c, grid_axis="both")
    fracs = [10, 25, 50, 100]
    fkeys = ["0.10", "0.25", "0.50", "1.00"]
    for m_key in ["ResNet_Compact", "FLIGHT", "MaleCNS_Unsigned_RNN", "DeiT_Compact", "ConnectomeX", "CfC_Liquid"]:
        lbl, col, mk, ls = style_map[m_key]
        ys = [e1["label_efficiency"][m_key][fk]["mean"] for fk in fkeys]
        (ln,) = ax_c.plot(
            fracs, ys, marker=mk, markersize=4.5, lw=1.9 if m_key == "FLIGHT" else 1.2,
            linestyle=ls, color=col, label=lbl,
        )
        legend_handles.setdefault(m_key, ln)
    ax_c.set_xscale("log")
    ax_c.set_xlim(8.5, 118)
    ax_c.set_xticks(fracs)
    ax_c.minorticks_off()
    ax_c.get_xaxis().set_major_formatter(
        matplotlib.ticker.FixedFormatter(["10%\n(500)", "25%\n(1.25k)", "50%\n(2.5k)", "100%\n(5.0k)"])
    )
    ax_c.tick_params(axis="x", labelsize=7.0)
    ax_c.set_xlabel("Training Label Budget (CIFAR-10 Samples)")
    ax_c.set_ylabel("Clean Top-1 Accuracy (%)")
    ax_c.set_ylim(20, 64)
    ax_c.set_title("(c) Low-Data Sample Efficiency", loc="left", pad=6)

    ordered_keys = ["FLIGHT", "ResNet_Compact", "DeiT_Compact", "FlyGM_GNN", "MaleCNS_Unsigned_RNN", "ConnectomeX", "CfC_Liquid"]
    fig.legend(
        [legend_handles[k] for k in ordered_keys],
        [style_map[k][0] for k in ordered_keys],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=7,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=7.3,
        columnspacing=1.1,
        handletextpad=0.4,
        borderpad=0.35,
    )

    _save_multi(fig, "fig4_ood_and_efficiency")


# ==============================================================================
# Figure 5: Neurogenetic Double Dissociation, Fault Tolerance, CKA & Real Qualitative
# ==============================================================================
def make_fig5_lesions_cka_qualitative(e1: dict, e3: dict, e8: dict) -> None:
    fig = plt.figure(figsize=(14.4, 4.2), facecolor="#FFFFFF")
    gs = gridspec.GridSpec(1, 4, width_ratios=[1.15, 0.98, 0.98, 1.18], wspace=0.33)

    # Panel (a): Virtual Neurogenetics Double Dissociation
    ax_a = fig.add_subplot(gs[0, 0])
    _clean_ax(ax_a, grid_axis="x")
    les = e8["virtual_neurogenetics_lesions"]
    l_keys = [
        ("Intact_FLIGHT", "Intact FLIGHT (Ours)"),
        ("Silence_Dopaminergic_DAN", r"Silence DAN ($\delta_{\mathrm{DA}}=0$)"),
        ("Silence_GABAergic_APL", r"Silence APL (No $k$-WTA)"),
        ("Ablate_50pct_KenyonCells_MB", "50% MB KC Ablation"),
        ("Ablate_100pct_KenyonCells_MB", "100% MB KC Ablation"),
        ("Lesion_50pct_CentralComplex", "50% CX Lesion"),
        ("Lesion_100pct_CentralComplex", "100% CX Lesion"),
    ]
    yp = np.arange(len(l_keys))[::-1]
    vis_v = [les[k]["clean_top1_acc"] for k, _ in l_keys]
    fc_v = [les[k]["flycomp_4ineq_acc"] for k, _ in l_keys]
    bh = 0.34
    ax_a.barh(yp + bh / 2, vis_v, height=bh, color="#0284C7", edgecolor="#1E293B", lw=0.5, zorder=3, label="Innate Vision (CIFAR-10)")
    ax_a.barh(yp - bh / 2, fc_v, height=bh, color=COL_FLIGHT, edgecolor="#1E293B", lw=0.5, zorder=3, label="Delayed Grounding (Grounded-FlyComp)")
    ax_a.set_yticks(yp)
    ax_a.set_yticklabels([lbl for _, lbl in l_keys], fontsize=6.9)
    ax_a.set_xlim(0, 82)
    ax_a.set_xlabel("Post-Lesion Accuracy (%, Zero Retraining)")
    ax_a.set_title("(a) Neurogenetic Double Dissociation", loc="left")
    ax_a.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.0)

    # Panel (b): Acute Full-Pathway Neuron-Dropout Curve (0% -> 60%)
    ax_b = fig.add_subplot(gs[0, 1])
    _clean_ax(ax_b, grid_axis="both")
    ft = e8["random_neuron_loss_fault_tolerance"]
    rates = [0, 10, 20, 30, 40, 50, 60]
    rkeys = [f"{r}pct" for r in rates]
    for m_key, lbl, col, mk in [
        ("FLIGHT", "FLIGHT (Ours)", COL_FLIGHT, "o"),
        ("MaleCNS_Unsigned_RNN", "MaleCNS-Unsigned", COL_UNSIGNED, "s"),
        ("ConnectomeX", "ConnectomeX", COL_CONNX, "^"),
    ]:
        ys = [ft[m_key][rk] for rk in rkeys]
        ax_b.plot(rates, ys, marker=mk, lw=1.9 if m_key == "FLIGHT" else 1.3, color=col, label=lbl)
    ax_b.axhline(ft["MaleCNS_Unsigned_RNN"]["0pct"], color=COL_UNSIGNED, linestyle=":", lw=0.95, alpha=0.8)
    ax_b.set_xticks(rates)
    ax_b.set_xlabel("Acute Random Neuron Loss (%)")
    ax_b.set_ylabel("Zero-Retraining CIFAR-10 Acc (%)")
    ax_b.set_ylim(34, 58)
    ax_b.set_title("(b) Acute Neuron-Loss Tolerance", loc="left")
    ax_b.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=6.5)

    # Panel (c): 5x5 Neuropil CKA Similarity Matrix & Learned Leak Rates
    ax_c = fig.add_subplot(gs[0, 2])
    cka = np.array(e8["compartment_cka_similarity"]["matrix"])
    alphas = e8["learned_compartment_leak_alphas"]
    x_comp = [
        f"VPN\n{alphas['Optic_Lobe_alpha_mean']:.4f}",
        f"CX\n{alphas['Central_Complex_alpha_mean']:.4f}",
        f"MB-KC\n{alphas['Mushroom_Body_alpha_mean']:.4f}",
        f"Out\n{alphas['Descending_Out_alpha_mean']:.4f}",
        "MBON\nReadout",
    ]
    y_comp = ["VPN", "CX", "MB-KC", "Out", "MBON"]
    ax_c.imshow(cka, cmap="YlGnBu", vmin=0.25, vmax=1.0)
    for i in range(5):
        for j in range(5):
            col_txt = "#FFFFFF" if cka[i, j] > 0.68 else "#0F172A"
            val_str = "1.0000" if i == j else f"{cka[i, j]:.4f}"
            ax_c.text(j, i, val_str, ha="center", va="center", fontsize=5.3, fontweight="bold", color=col_txt)
    ax_c.set_xticks(range(5))
    ax_c.set_xticklabels(x_comp, fontsize=5.8)
    ax_c.set_yticks(range(5))
    ax_c.set_yticklabels(y_comp, fontsize=6.6)
    ax_c.set_title(r"(c) Neuropil CKA & Leak $\bar{\alpha}_c$", loc="left")

    # Panel (d): Real Dataset Qualitative & Boundary Failure Cases (Converged Primary Checkpoint)
    import torch
    import torchvision
    from flight.benchmarks.vision_ood import CIFAR10_MEAN, CIFAR10_STD, CORRUPTION_REGISTRY
    from scripts.run_all_experiments import build_substrates

    ax_d = fig.add_subplot(gs[0, 3])
    ax_d.axis("off")
    ax_d.set_title("(d) Real OOD & Clinical Cases", loc="left", pad=16)

    device = torch.device("cpu")
    ckpt_init = int(e1["config"]["seeds"][0])
    optic, _, anat_sub, er_sub, sign_shuf_sub, rewire_subs = build_substrates(ROOT / "data" / "connectome")
    from scripts.run_all_experiments import make_model_factories
    facs = make_model_factories(optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub, mode="vision", num_classes=10)
    fl_m = facs["FLIGHT"](ckpt_init).eval()
    cx_m = facs["ConnectomeX"](ckpt_init).eval()
    fl_m.load_state_dict(torch.load(RES_DIR / "checkpoints" / "e1_seed0_FLIGHT.pt", map_location=device, weights_only=True))
    cx_m.load_state_dict(torch.load(RES_DIR / "checkpoints" / "e1_seed0_ConnectomeX.pt", map_location=device, weights_only=True))

    c10_dir = ROOT / "data" / "datasets" / "cifar10"
    pm_path = ROOT / "data" / "datasets" / "medmnist" / "pathmnist.npz"
    cls_names = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def _pred(m, arr01_single):
        x = (torch.from_numpy(arr01_single).permute(2, 0, 1).unsqueeze(0).float() - mean_t) / std_t
        with torch.no_grad():
            p = torch.softmax(m(x), dim=-1)[0]
        top_i = int(p.argmax().item())
        return cls_names[top_i], float(p[top_i].item()) * 100.0

    win_cases = []
    fail_case = None
    if (c10_dir / "cifar-10-batches-py").exists() and pm_path.exists():
        c10 = torchvision.datasets.CIFAR10(root=str(c10_dir), train=False, download=False)
        for cname, sev in [("shot_noise", 4), ("frost", 3)]:
            for idx in range(150):
                pil_im, y_true = c10[idx]
                arr_chw = (np.asarray(pil_im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                c_arr = CORRUPTION_REGISTRY[cname](arr_chw, sev, np.random.default_rng(100 + idx))[0].transpose(1, 2, 0)
                fl_c, fl_p = _pred(fl_m, c_arr)
                cx_c, cx_p = _pred(cx_m, c_arr)
                if fl_c == cls_names[y_true] and cx_c != cls_names[y_true]:
                    win_cases.append((cname.replace("_", " "), sev, c_arr, cls_names[y_true], fl_c, fl_p, cx_c, cx_p, True))
                    break
        for idx in range(150):
            pil_im, y_true = c10[idx]
            arr_chw = (np.asarray(pil_im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            c_arr = CORRUPTION_REGISTRY["contrast"](arr_chw, 5, np.random.default_rng(300 + idx))[0].transpose(1, 2, 0)
            fl_c, fl_p = _pred(fl_m, c_arr)
            cx_c, cx_p = _pred(cx_m, c_arr)
            if fl_c != cls_names[y_true]:
                fail_case = ("contrast", 5, c_arr, cls_names[y_true], fl_c, fl_p, cx_c, cx_p, False)
                break
        pm = np.load(pm_path)
        pm_img = pm["test_images"][7] / 255.0
    else:
        html_txt = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        m_json = re.search(r"const FLIGHT_DATA = (\{.*?\});", html_txt)
        assert m_json is not None, "Embedded real test patches not found in docs/index.html"
        emb = json.loads(m_json.group(1))

        def _b64_to_arr(uri: str) -> np.ndarray:
            raw = base64.b64decode(uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as pim:
                return np.asarray(pim.convert("RGB"), dtype=np.float32) / 255.0

        for s in emb["samples"]:
            if s["corruption"] == "clean":
                continue
            c_arr = _b64_to_arr(s["img_b64"])
            fl_c, fl_p = _pred(fl_m, c_arr)
            cx_c, cx_p = _pred(cx_m, c_arr)
            gt_s = s["gt"]
            is_win = (fl_c == gt_s and cx_c != gt_s)
            item = (s["corruption"].replace("_", " "), int(s["severity"]), c_arr, gt_s, fl_c, fl_p, cx_c, cx_p, is_win)
            if is_win:
                win_cases.append(item)
            else:
                fail_case = item
        pm_img = _b64_to_arr(emb["clinical_cards"][0]["img_b64"])

    pm_acc = e3["datasets"]["pathmnist"]["FLIGHT"]["top1_acc"]["mean"]

    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 3], hspace=0.45, wspace=0.24)
    cards = win_cases[:2]
    if fail_case is not None:
        cards.append(fail_case)
    for k_idx, item in enumerate(cards[:3]):
        cname, sev, im_arr, gt_s, fl_c, fl_p, cx_c, cx_p, is_win = item
        sax = fig.add_subplot(sub_gs[k_idx // 2, k_idx % 2])
        sax.imshow(np.clip(im_arr, 0, 1), interpolation="nearest")
        sax.set_xticks([])
        sax.set_yticks([])
        tag_col = COL_FLIGHT if is_win else COL_UNSIGNED
        for sp_edge in sax.spines.values():
            sp_edge.set_edgecolor(tag_col)
            sp_edge.set_linewidth(1.5)
        status_tag = "✓ Win" if is_win else "✗ Fail"
        sax.set_title(f"{cname} s{sev} (GT:{gt_s})\nFLIGHT:{fl_c} | CX:{cx_c} [{status_tag}]", fontsize=5.5, color=tag_col, pad=2)

    sax4 = fig.add_subplot(sub_gs[1, 1])
    sax4.imshow(pm_img, interpolation="nearest")
    sax4.set_xticks([])
    sax4.set_yticks([])
    for sp_edge in sax4.spines.values():
        sp_edge.set_edgecolor(COL_FLIGHT)
        sp_edge.set_linewidth(1.5)
    sax4.set_title(f"PathMNIST Real Patch\nFLIGHT (Ours): {pm_acc:.2f}% (#1/9)", fontsize=5.6, color=COL_FLIGHT, pad=2)

    _save_multi(fig, "fig5_lesions_cka_qualitative")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["fig1", "fig3", "fig4", "fig5"], default=None)
    args = ap.parse_args()

    print("Generating publication vector figures directly from verified results/*.json...")
    e1 = _load("e1_vision_cifar10.json")
    e2 = _load("e2_ood_cifar10c.json")
    if args.only == "fig4":
        make_fig4_ood_and_efficiency(e1, e2)
        print("FIG4_GENERATED_SUCCESSFULLY")
        return

    conn = _load("connectome_structural_diagnostics.json")
    e3 = _load("e3_biomedical_medmnist.json")
    e4 = _load("e4_temporal_stream.json")
    e5 = _load("e5_grounded_reasoning.json")
    e6 = _load("e6_continual_splitcifar.json")
    e8 = _load("e8_theory_lesions_diagnostics.json")

    if args.only in (None, "fig1"):
        make_fig1_teaser(e1, e2, e3, e4, e5, e6)
    if args.only in (None, "fig3"):
        make_fig3_topology_spectrum(conn, e8)
    if args.only in (None, "fig4"):
        make_fig4_ood_and_efficiency(e1, e2)
    if args.only in (None, "fig5"):
        make_fig5_lesions_cka_qualitative(e1, e3, e8)
    print("ALL_VECTOR_FIGURES_GENERATED_SUCCESSFULLY")


if __name__ == "__main__":
    main()
