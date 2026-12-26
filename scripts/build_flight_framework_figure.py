#!/usr/bin/env python3
r"""Surgical 300-DPI super-resolution & real-dataset input polisher for FLIGHT framework figure
(assets/flight_framework.{png,pdf} and 3 venue copies, 2688 x 1512 px, exact 2x of 1344 x 756).

Preserves 100% of the clean closed outer/inner borders and pure-white VERIAS academic style of
assets/flight_full_v3_base.png while:
1. Replacing the synthetic cartoon mountain-sun noisy thumbnail in both 'Sensory Inputs' and Stage 1
   'Visual & Connectome Inputs' with the real CIFAR-10-C corrupted aircraft benchmark image patch from
   assets/flight_preserved_inputs.png (alongside the real natural image, PathMNIST H&E histology, ChestMNIST
   chest X-ray, and FlyWire v783 + FlyVis whole-brain connectome).
2. Polishing micro-subscripts on pure #FFFFFF white:
   - Callout 2 ('Working-Memory Erasure'): crisp t_1, t_2, t_3, t_4
   - Stage 1 Right ('Dendritic Compilation'): crisp /(1 + g_i) and Compiled W_eff
   - Stage 3 Left: crisp DAN (\delta_DA) and \Omega_z Cosine Homeostasis.
"""

from __future__ import annotations

import io
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
import pikepdf
import pymupdf


REPO = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO / "assets"
BASE_PLATE = ASSETS_DIR / "flight_full_v3_base.png"
PRESERVED_INPUTS = ASSETS_DIR / "flight_preserved_inputs.png"
PAPERS_DIRS = [
    REPO / "papers" / "icml2027" / "figures",
    REPO / "papers" / "iccv2027" / "figures",
    REPO / "papers" / "neurips2027" / "figures",
]

C_INK = "#111827"


def scrub_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata(
        {
            k: ""
            for k in (
                "format",
                "title",
                "author",
                "subject",
                "keywords",
                "creator",
                "producer",
                "creationDate",
                "modDate",
                "trapped",
            )
        }
    )
    doc.del_xml_metadata()
    tmp1 = pdf_path.with_suffix(".tmp1.pdf")
    doc.save(str(tmp1), garbage=4, deflate=True, clean=False)
    doc.close()
    tmp2 = pdf_path.with_suffix(".tmp2.pdf")
    with pikepdf.open(tmp1) as pdf:
        for obj in pdf.objects:
            try:
                if isinstance(obj, pikepdf.Dictionary) and "/PTEX.Fullbanner" in obj:
                    del obj["/PTEX.Fullbanner"]
            except Exception:
                pass
        with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
            meta.clear()
        if "/Metadata" in pdf.Root:
            del pdf.Root["/Metadata"]
        for k in list(pdf.docinfo.keys()):
            del pdf.docinfo[k]
        pdf.save(str(tmp2), deterministic_id=True)
    tmp1.unlink(missing_ok=True)
    tmp2.replace(pdf_path)


def extract_real_cifar10c_patch() -> Image.Image:
    """Extract pure interior pixels of the real CIFAR-10-C corrupted aircraft patch (zero border/margin)."""
    pim = Image.open(PRESERVED_INPUTS).convert("RGB")
    return pim.crop((335, 251, 446, 362))


def preclean_raw_plate(raw: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int], int]:
    arr = raw.copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 248) & ((mx - mn) <= 4)] = 255

    top_rect = (145, 115, 216, 167)
    s1_rect = (142, 515, 185, 548)

    # 1. Callout 2 ('Working-Memory Erasure') t_1..t_4 strictly above Callout 2 bottom dashed border (y<=358)
    arr[348:359, 569:623] = 255

    # 2. Stage 1 Right ('Dendritic Compilation') /(1 + g_i) & Compiled W_eff strictly inside dashed border (x<=422, y<=686)
    arr[585:598, 366:404] = 255
    arr[674:686, 352:418] = 255

    # 3. Stage 3 Left ('Zonal 3-Factor Plasticity'): erase ONLY '(5_DA)' right of 'DAN' (x>=1046, y=522..536)
    #    Let's verify exact x split between 'DAN' and '(5_DA)' dynamically!
    dan_row = arr[523:536, 1024:1074]
    col_has_ink = (dan_row.min(axis=2) < 215).any(axis=0)
    # Find whitespace gap after 'DAN' around rel x=15..28 (abs x=1039..1052)
    gap_cols = [c for c in range(14, 30) if not col_has_ink[c]]
    split_x = 1024 + (gap_cols[-1] if gap_cols else 22)
    arr[522:536, split_x:1074] = 255

    # 4. Stage 3 Bottom-Left ('Zonal MBON Consolidation'): '\Omega_3 Cosine Homeostasis' strictly inside dashed box
    arr[674:686, 935:1055] = 255

    # 5. Top-Right ('21-Graph Collapse'): erase deformed 'Maslov-Sneppen Nulls' circle cluster & fuzzy 'Rank 20 / 21' dot
    #    Leave 'Maslov-Sneppen' (x>=1212, y=122..136), 'Nulls' (x>=1240, y=139..153), and 'Rank 20 / 21' (x>=1208) intact!
    arr[130:138, 1174:1210] = 255
    arr[138:181, 1174:1226] = 255
    arr[223:240, 1189:1208] = 255

    # 6. Stage 3 Bottom-Right ('Continual & Vision Readout'): erase all 4 scatter clusters containing collapsed dot artifacts
    #    (strictly between 'T1..T5' at y<=593 and 'Rank 1 / 21 | #1 MedMNIST' at y>=671)
    arr[596:668, 1152:1264] = 255

    return arr, top_rect, s1_rect, split_x


def main() -> int:
    W, H = 2688, 1512
    dpi = 300.0

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    raw_im = Image.open(BASE_PLATE).convert("RGB")
    rw, rh = raw_im.size  # 1344 x 756
    S = W / float(rw)     # exact 2.0

    cleaned_raw, top_rect, s1_rect, split_x = preclean_raw_plate(np.array(raw_im))
    up_im = Image.fromarray(cleaned_raw).resize((W, H), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=88, threshold=3))
    canvas = np.array(up_im, dtype=np.uint8)

    mx_u = canvas.max(axis=2).astype(np.int32)
    mn_u = canvas.min(axis=2).astype(np.int32)
    canvas[(mn_u >= 250) & ((mx_u - mn_u) <= 4)] = 255

    # Composite the real CIFAR-10-C corrupted aircraft patch at full 300-DPI resolution into both slots
    real_c10c = extract_real_cifar10c_patch()
    for rx0, ry0, rx1, ry1 in (top_rect, s1_rect):
        ux0, uy0, ux1, uy1 = int(round(rx0 * S)), int(round(ry0 * S)), int(round(rx1 * S)), int(round(ry1 * S))
        patch = real_c10c.resize((ux1 - ux0, uy1 - uy0), Image.Resampling.LANCZOS)
        canvas[uy0:uy1, ux0:ux1] = np.asarray(patch, dtype=np.uint8)

    def m_pt(xr: float, yr: float) -> tuple[float, float]:
        return (xr * S, yr * S)

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    # 1. Callout 2 crisp t_1..t_4
    for idx, xc in enumerate((574.0, 588.0, 602.0, 616.0), start=1):
        ax.text(*m_pt(xc, 353.2), rf"$t_{idx}$", fontsize=pt(19.0), color=C_INK, ha="center", va="center", zorder=9)

    # 2. Stage 1 Right crisp /(1 + g_i) & Compiled W_eff
    ax.text(*m_pt(384.5, 591.5), r"$/(1 + g_i)$", fontsize=pt(19.5), color=C_INK, ha="center", va="center", zorder=9)
    ax.text(
        *m_pt(384.5, 679.8),
        "Compiled " + r"$\mathbf{W}_{\mathrm{eff}}$",
        fontsize=pt(19.0),
        family="sans-serif",
        color=C_INK,
        ha="center",
        va="center",
        zorder=9,
    )

    # 3. Stage 3 Top-Left crisp (\delta_DA) right of DAN
    ax.text(
        *m_pt(split_x + 1.5, 529.5),
        r"$(\delta_{\mathrm{DA}})$",
        fontsize=pt(18.5),
        color=C_INK,
        ha="left",
        va="center",
        zorder=9,
    )

    # 4. Stage 3 Bottom-Left crisp \Omega_z Cosine Homeostasis
    ax.text(
        *m_pt(995.0, 679.8),
        r"$\Omega_z$" + " Cosine Homeostasis",
        fontsize=pt(19.0),
        family="sans-serif",
        color=C_INK,
        ha="center",
        va="center",
        zorder=9,
    )

    # 5. Top-Right ('21-Graph Collapse'): crisp, mathematically round, zero-overlap Maslov-Sneppen Nulls circles
    #    Minimum center-to-center distance >= 8.6 raw px for radius = 3.35 raw px -> zero overlap or distortion!
    null_cx, null_cy = 1198.5, 155.5
    null_nodes = [
        # Outer 10-circle ring (R = 16.2 raw px)
        *(
            (
                null_cx + 16.2 * np.cos(np.deg2rad(ang)),
                null_cy + 16.2 * np.sin(np.deg2rad(ang)),
                ang in (-72, -36),
            )
            for ang in (-108, -72, -36, 0, 36, 72, 108, 144, 180, -144)
        ),
        # Inner 5-circle ring (R = 7.6 raw px -> chord = 2*7.6*sin(36 deg) = 8.93 raw px > 6.7 raw px!)
        *(
            (
                null_cx + 7.6 * np.cos(np.deg2rad(ang)),
                null_cy + 7.6 * np.sin(np.deg2rad(ang)),
                False,
            )
            for ang in (-90, -18, 54, 126, 198)
        ),
    ]
    # Thin subtle graph edges inside the null cluster for authentic connectome-null look
    for i_n in range(10, 15):
        nx0, ny0, _ = null_nodes[i_n]
        nx1, ny1, _ = null_nodes[10 + ((i_n - 9) % 5)]
        ax.plot([nx0 * S, nx1 * S], [ny0 * S, ny1 * S], color="#94A3B8", linewidth=pt(1.1), zorder=6)
    for nx, ny, is_teal in null_nodes:
        fc = "#7FB5B5" if is_teal else "#CBD5E1"
        ec = "#1F4E52" if is_teal else "#334155"
        ax.add_patch(
            Circle(
                m_pt(float(nx), float(ny)),
                radius=3.3 * S,
                facecolor=fc,
                edgecolor=ec,
                linewidth=pt(1.8),
                zorder=8,
            )
        )
    # Crisp round Rank 20 / 21 terracotta circle
    ax.add_patch(
        Circle(
            m_pt(1197.0, 231.0),
            radius=3.8 * S,
            facecolor="#D47A6A",
            edgecolor="#5C241B",
            linewidth=pt(1.9),
            zorder=8,
        )
    )

    # 6. Stage 3 Bottom-Right ('Continual & Vision Readout'): 4 crisp, round, zero-overlap embedding clusters
    #    Each cluster has 1 center circle + 7 outer ring circles (R = 9.0 raw px -> chord = 7.81 raw px > 2*2.75 = 5.5 raw px!)
    cluster_specs = [
        (1176.0, 619.5, "#6AA0A2", "#23494B", 12.0),   # Sage-teal cluster
        (1221.0, 614.0, "#D9AC6B", "#6E4D1F", 28.0),   # Warm-ochre cluster
        (1185.0, 651.0, "#D27D67", "#6B2E1F", 40.0),   # Terracotta cluster
        (1230.0, 648.5, "#7F99B5", "#2F455E", 18.0),   # Steel-slate cluster
    ]
    for ccx, ccy, c_fc, c_ec, phase_deg in cluster_specs:
        pts = [(ccx, ccy)] + [
            (
                ccx + 9.2 * np.cos(np.deg2rad(phase_deg + k * (360.0 / 7.0))),
                ccy + 9.2 * np.sin(np.deg2rad(phase_deg + k * (360.0 / 7.0))),
            )
            for k in range(7)
        ]
        for px_c, py_c in pts:
            ax.add_patch(
                Circle(
                    m_pt(float(px_c), float(py_c)),
                    radius=2.75 * S,
                    facecolor=c_fc,
                    edgecolor=c_ec,
                    linewidth=pt(1.45),
                    zorder=8,
                )
            )

    out_png = ASSETS_DIR / "flight_framework.png"
    out_pdf = ASSETS_DIR / "flight_framework.pdf"

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none", pil_kwargs={"pnginfo": None})
    buf.seek(0)
    final_im = Image.open(buf).convert("RGB")
    if final_im.size != (W, H):
        final_im = final_im.resize((W, H), Image.Resampling.LANCZOS)
    Image.fromarray(np.asarray(final_im)).save(out_png, format="PNG", optimize=True)

    fig.savefig(
        out_pdf,
        format="pdf",
        dpi=dpi,
        facecolor="#FFFFFF",
        edgecolor="none",
        metadata={"Creator": None, "Producer": None, "Title": None, "Author": None, "CreationDate": None},
    )
    plt.close(fig)
    scrub_pdf(out_pdf)

    for pdir in PAPERS_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, pdir / "flight_framework.png")
        shutil.copy2(out_pdf, pdir / "flight_framework.pdf")

    print(f"[SAVED PURE-WHITE FLIGHT] {out_png} ({final_im.size}) + 3 venue copies (split_x={split_x})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
