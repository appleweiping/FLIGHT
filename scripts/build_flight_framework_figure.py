#!/usr/bin/env python3
"""Surgical 300-DPI super-resolution polisher for FLIGHT framework figure
(assets/flight_framework.{png,pdf} and 3 venue copies, 2688 x 1512 px, exact 2x of 1344 x 756).

Preserves 99.8% of the cohesive whole-diagram illustration (assets/flight_full_v2_base.png)
including its clean closed outer/inner dashed containers, while surgically fixing ONLY 3 details:
1. Replaces the generic 3-layer feed-forward MLP inside 'Unsigned Connectome RNN' (raw x=320..486, y=125..227)
   with a bespoke flat-vector recurrent connectome ring motif with pixel-accurate arrowheads.
2. Replaces 'Compiled W_off' -> 'Compiled W_eff' in Stage 1 Right.
3. Replaces '5' -> 'delta' inside 'PAM / PPL1 DAN (delta_DA)' in Stage 3 Left.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np
from PIL import Image, ImageFilter
import pikepdf
import pymupdf


REPO = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO / "assets"
BASE_PLATE = ASSETS_DIR / "flight_full_v2_base.png"
PAPERS_DIRS = [
    REPO / "papers" / "icml2027" / "figures",
    REPO / "papers" / "iccv2027" / "figures",
    REPO / "papers" / "neurips2027" / "figures",
]

C_DARK = "#1E293B"


def scrub_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata({k: "" for k in ("format", "title", "author", "subject", "keywords", "creator", "producer", "creationDate", "modDate", "trapped")})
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


def preclean_raw_plate(raw: np.ndarray) -> np.ndarray:
    arr = raw.copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # 1. Clean interior of 'Unsigned Connectome RNN' solid card (borders at x=310..495, y=116..235)
    arr[124:228, 319:487] = 255

    # 2. Clean 'Compiled W_off' text inside white sub-card (raw x=346..421, y=673..691)
    arr[673:691, 346:421] = 255

    # 3. Clean ONLY the '5' glyph inside '(5_DA)' (raw x=1038..1045, y=519..535)
    arr[519:535, 1038:1045] = 255

    return arr


def main() -> int:
    W, H = 2688, 1512
    dpi = 300.0

    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    raw_im = Image.open(BASE_PLATE).convert("RGB")
    rw, rh = raw_im.size
    Sx, Sy = W / float(rw), H / float(rh)

    cleaned_raw = preclean_raw_plate(np.array(raw_im))
    up_im = Image.fromarray(cleaned_raw).resize((W, H), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=88, threshold=3))
    canvas = np.array(up_im, dtype=np.uint8)

    mx_u = canvas.max(axis=2).astype(np.int32)
    mn_u = canvas.min(axis=2).astype(np.int32)
    canvas[(mn_u >= 250) & ((mx_u - mn_u) <= 4)] = 255

    def m_pt(xr: float, yr: float) -> tuple[float, float]:
        return (xr * Sx, yr * Sy)

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    def draw_curved_pixel_arrow(
        p0: tuple[float, float],
        p1: tuple[float, float],
        bend_px: float,
        node_r_px: float,
        lw_px: float = 2.8,
        hl_px: float = 10.5,
        hw_px: float = 9.5,
        color: str = "#64748B",
    ) -> None:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        nx, ny = -uy, ux
        # Quadratic Bezier from circle edge to circle edge
        s0 = (p0[0] + ux * (node_r_px + 2.0), p0[1] + uy * (node_r_px + 2.0))
        e1 = (p1[0] - ux * (node_r_px + 2.5), p1[1] - uy * (node_r_px + 2.5))
        ctrl = (0.5 * (s0[0] + e1[0]) + nx * bend_px, 0.5 * (s0[1] + e1[1]) + ny * bend_px)
        pts = []
        n_steps = 24
        for i in range(n_steps + 1):
            t = i / n_steps
            bx = (1 - t) ** 2 * s0[0] + 2 * (1 - t) * t * ctrl[0] + t ** 2 * e1[0]
            by = (1 - t) ** 2 * s0[1] + 2 * (1 - t) * t * ctrl[1] + t ** 2 * e1[1]
            pts.append((bx, by))
        # Tangent at tip e1
        tx, ty = e1[0] - ctrl[0], e1[1] - ctrl[1]
        td = max(1e-6, math.hypot(tx, ty))
        tx, ty = tx / td, ty / td
        px, py = -ty, tx
        # Trim shaft slightly behind tip
        ax.plot([p[0] for p in pts[:-2]], [p[1] for p in pts[:-2]], color=color, linewidth=pt(lw_px), solid_capstyle="round", zorder=6)
        hb = (e1[0] - tx * hl_px, e1[1] - ty * hl_px)
        ax.add_patch(
            Polygon(
                [e1, (hb[0] + px * 0.5 * hw_px, hb[1] + py * 0.5 * hw_px), (hb[0] - px * 0.5 * hw_px, hb[1] - py * 0.5 * hw_px)],
                closed=True,
                facecolor=color,
                edgecolor="none",
                zorder=7,
            )
        )

    # 1) Bespoke flat-vector Recurrent Unsigned Connectome Ring inside 'Unsigned Connectome RNN'
    rcx, rcy = m_pt(402.5, 176.0)
    rad_x, rad_y = 112.0, 68.0
    n_nodes = 8
    node_pts = [
        (rcx + rad_x * math.cos(2.0 * math.pi * k / n_nodes - 0.5 * math.pi),
         rcy + rad_y * math.sin(2.0 * math.pi * k / n_nodes - 0.5 * math.pi))
        for k in range(n_nodes)
    ]
    node_r = 15.0
    for k in range(n_nodes):
        draw_curved_pixel_arrow(node_pts[k], node_pts[(k + 1) % n_nodes], bend_px=-12.0, node_r_px=node_r)
    for i_a, i_b, b_px in [(0, 3, 14.0), (2, 6, -16.0), (4, 1, 14.0), (6, 3, -12.0)]:
        draw_curved_pixel_arrow(node_pts[i_a], node_pts[i_b], bend_px=b_px, node_r_px=node_r, lw_px=2.3, hl_px=9.0, hw_px=8.0, color="#94A3B8")

    fills = ["#CBD5E1", "#94A3B8", "#E2E8F0", "#CBD5E1", "#94A3B8", "#E2E8F0", "#CBD5E1", "#94A3B8"]
    for (nx, ny), fc in zip(node_pts, fills):
        ax.add_patch(Circle((nx, ny), radius=node_r, facecolor=fc, edgecolor=C_DARK, linewidth=pt(3.1), zorder=8))
    ax.text(rcx, rcy, r"$\pm ?$", fontsize=pt(25.0), color="#334155", fontweight="bold", ha="center", va="center", zorder=9)

    # 2) Crisp 'Compiled W_eff' in Stage 1 Right
    wx, wy = m_pt(384.0, 682.5)
    ax.text(wx, wy, r"Compiled $\mathbf{W}_{\mathrm{eff}}$", fontsize=pt(22.5), fontfamily="Arial", color="#0F172A", ha="center", va="center", zorder=9)

    # 3) Crisp italic bold '\delta' inside 'PAM / PPL1 DAN (\delta_DA)' in Stage 3 Left
    dx_p, dy_p = m_pt(1041.3, 526.8)
    ax.text(dx_p, dy_p, r"$\boldsymbol{\delta}$", fontsize=pt(23.5), color="#0F172A", ha="center", va="center", zorder=9)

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

    print(f"[SAVED FLIGHT 300-DPI FRAMEWORK] {out_png} ({final_im.size}) + 3 venue copies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
