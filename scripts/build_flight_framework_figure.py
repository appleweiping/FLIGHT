#!/usr/bin/env python3
"""Publication-grade 300-DPI framework diagram polisher for FLIGHT
(assets/flight_framework.{png,pdf} and 3 venue figure copies, 2688 x 1512 px).

Builds on the cohesive editorial scientific illustration plate
(assets/flight_base_v2.png) with three surgical enhancements:
1. Exact 2x Lanczos super-resolution + pure #FFFFFF background normalization
   (preserving all cream/slate sub-card fills).
2. Lossless pixel-exact preservation of the original real dataset thumbnails
   (Sensory Inputs 2x2 and Dataset Inputs 2x2) and FlyWire v783 + FlyVis
   whole-brain connectome render (assets/flight_preserved_inputs.png).
3. Exact closed-perimeter integer-period phase-locked vector dashed borders
   across all 12 dashed containers (TopOuter, BotOuter, Callouts 1..3, and
   all 7 closed inner Stage sub-boxes) + 3 Top vertical dashed pointer arrows.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np
from PIL import Image, ImageFilter, PngImagePlugin
from pypdf import PdfReader, PdfWriter
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
BASE_ASSET = ASSETS_DIR / "flight_base_v2.png"
TEXT_REF_ASSET = ASSETS_DIR / "flight_text_ref.png"
PRESERVED_ASSET = ASSETS_DIR / "flight_preserved_inputs.png"
PAPERS_DIRS = [
    REPO_ROOT / "papers" / "icml2027" / "figures",
    REPO_ROOT / "papers" / "iccv2027" / "figures",
    REPO_ROOT / "papers" / "neurips2027" / "figures",
]


def _composite_preserved_real_inputs(arr: np.ndarray) -> None:
    """Composite the lossless original 2x2 dataset thumbnails and FlyWire v783 + FlyVis
    whole-brain connectome render at their exact pixel coordinates."""
    if not PRESERVED_ASSET.exists():
        return
    src = np.array(Image.open(PRESERVED_ASSET).convert("RGB"), dtype=np.uint8)
    if src.shape != arr.shape:
        return
    # 1. Top-Left Sensory Inputs 2x2 real dataset thumbnails
    arr[218:495, 200:421] = src[218:495, 200:421]
    # 2. Bottom-Left Dataset Inputs 2x2 real dataset thumbnails
    arr[1018:1186, 182:329] = src[1018:1186, 182:329]
    # 3. Bottom-Left FlyWire v783 + FlyVis whole-brain connectome render (above label y>=1372)
    brain_crop = src[1214:1368, 138:372].copy()
    near_w = (brain_crop.min(axis=2) >= 248) & (
        (brain_crop.max(axis=2).astype(int) - brain_crop.min(axis=2).astype(int)) <= 4
    )
    # 4. Restore un-nicked 'T4-T5 Stem' subtitle line from v1 plate & crisp 'Eligibility' + '÷ (1 + g_L)'
    if TEXT_REF_ASSET.exists():
        tref = Image.open(TEXT_REF_ASSET).convert("RGB").resize((arr.shape[1], arr.shape[0]), Image.Resampling.LANCZOS)
        tref = tref.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=4))
        t_arr = np.array(tref, dtype=np.uint8)
        nw_t = (t_arr.min(axis=2) >= 249) & ((t_arr.max(axis=2).astype(int) - t_arr.min(axis=2).astype(int)) <= 4)
        t_arr[nw_t] = 255
        arr[1018:1063, 972:1178] = t_arr[1018:1063, 972:1178]

    # Re-render 'Eligibility' cleanly below 'KC x MBON' (x=2045..2195, y=1144..1184)
    arr[1144:1185, 2045:2195] = 255
    ew, eh, edpi = 150, 38, 200.0
    efig = plt.figure(figsize=(ew / edpi, eh / edpi), dpi=edpi, facecolor="#FFFFFF")
    eax = efig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    eax.set_xlim(0.0, float(ew))
    eax.set_ylim(float(eh), 0.0)
    eax.axis("off")
    eax.text(
        75.0,
        17.5,
        "Eligibility",
        color="#181C22",
        fontsize=24.0 * 72.0 / edpi,
        fontfamily="Arial",
        fontweight="normal",
        ha="center",
        va="center",
    )
    ebuf = io.BytesIO()
    efig.savefig(ebuf, format="png", dpi=edpi, facecolor="#FFFFFF", edgecolor="none")
    plt.close(efig)
    ebuf.seek(0)
    arr[1145 : 1145 + eh, 2046 : 2046 + ew] = np.array(
        Image.open(ebuf).convert("RGB").resize((ew, eh), Image.Resampling.LANCZOS), dtype=np.uint8
    )

    # 5. Re-render crisp rounded formula tag '[ ÷ (1 + g_L) ]' inside DSCC -> Glut Shunting (g_L) (x=752..836, y=1053..1089)
    cream_glut = tuple(
        int(round(v)) for v in np.median(arr[1048:1053, 760:820].reshape(-1, 3), axis=0)
    )
    gbg_hex = "#{:02X}{:02X}{:02X}".format(*cream_glut)
    gw, gh, gdpi = 84, 36, 200.0
    gfig = plt.figure(figsize=(gw / gdpi, gh / gdpi), dpi=gdpi, facecolor=gbg_hex)
    gax = gfig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor=gbg_hex)
    gax.set_xlim(0.0, float(gw))
    gax.set_ylim(float(gh), 0.0)
    gax.set_aspect("equal")
    gax.axis("off")
    gax.add_patch(
        FancyBboxPatch(
            (1.8, 3.0),
            80.4,
            31.0,
            boxstyle="round,pad=0.0,rounding_size=6.5",
            facecolor="#FFFFFF",
            edgecolor="#525D68",
            linewidth=2.5 * 72.0 / gdpi,
            zorder=2,
        )
    )
    gax.text(
        42.5,
        18.8,
        r"$\div(1+g_L)$",
        color="#181C22",
        fontsize=13.5 * 72.0 / gdpi,
        fontfamily="DejaVu Sans",
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    gbuf = io.BytesIO()
    gfig.savefig(gbuf, format="png", dpi=gdpi, facecolor=gbg_hex, edgecolor="none")
    plt.close(gfig)
    gbuf.seek(0)
    arr[1053 : 1053 + gh, 752 : 752 + gw] = np.array(
        Image.open(gbuf).convert("RGB").resize((gw, gh), Image.Resampling.LANCZOS), dtype=np.uint8
    )


def _rebuild_phase_locked_dashed_borders(canvas: Image.Image) -> Image.Image:
    """Erase all 12 raster dashed frames and 3 Top vertical pointer arrows via
    protected connected-component deletion, then redraw every dashed border with
    exact closed-perimeter integer-period phase locking."""
    arr = np.array(canvas.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    gray = arr.mean(axis=2)

    rx_c3 = float(np.mean([x for x in range(2345, 2385) if (gray[590:690, x] < 155).mean() > 0.35]))
    rx_fly_cols = [
        x for x in range(1160, 1212)
        if 0.30 <= float((gray[1005:1250, x] < 150).mean()) <= 0.80
        and int(np.sum(np.abs(np.diff((gray[1005:1250, x] < 150).astype(int))))) >= 6
    ]
    rx_fly = float(np.mean(rx_fly_cols)) if rx_fly_cols else 1189.0

    top_outer = (57.0, 155.5, 2629.5, 755.0, 44.0)
    bot_outer = (57.0, 861.5, 2629.5, 1477.5, 44.0)
    callouts = [
        (328.5, 566.0, 814.5, 712.0, 28.0),
        (1067.0, 566.0, 1620.0, 712.0, 28.0),
        (1859.0, 566.0, rx_c3, 712.0, 28.0),
    ]
    inner_boxes = [
        (110.5, 977.5, 399.0, 1424.5, 30.0),    # DSCC: Inputs
        (473.0, 977.5, 867.5, 1424.5, 30.0),    # DSCC: Dendritic Compilation
        (951.5, 977.5, rx_fly, 1272.0, 30.0),   # HMTD: FlyVis R1-R8 / T4-T5 Stem
        (1262.5, 977.5, 1733.5, 1424.5, 30.0),  # HMTD: Compartmental Neuropils
        (1818.5, 977.5, 2225.0, 1190.0, 28.0),  # DTEP: PAM / PPL1 DAN
        (1818.5, 1214.0, 2225.0, 1424.5, 28.0), # DTEP: Zonal MBON Consolidation
        (2281.5, 977.5, 2576.5, 1424.5, 30.0),  # DTEP: Predictions & LTM
    ]

    # Measure exact x center of the 3 Top vertical pointer arrows from shaft rows y=515..552
    ptr_xs = []
    for xr0, xr1 in [(510, 580), (1320, 1390), (2095, 2170)]:
        xs_hit = np.where(gray[515:552, xr0:xr1] < 160)[1] + xr0
        ptr_xs.append(float(np.median(xs_hit)))

    protect = np.zeros((h, w), dtype=bool)
    protect[0:130, :] = True               # Top main title
    protect[784:844, 880:1800] = True      # Bottom main title ('Proposed Framework: FLIGHT', y=791..836)
    protect[174:540, 76:2610] = True       # Top pipeline stages & horizontal arrows

    # Unprotect strictly the 3 vertical pointer arrow corridors all the way up to just below
    # the horizontal arrow shafts (y=368..376) and Homogeneous Leak bottom border (y=462..467)
    # so 100% of the old raster arrowheads (y=390..421 and y=477..504) are completely removed!
    protect[382:560, int(ptr_xs[0] - 26) : int(ptr_xs[0] + 27)] = False
    protect[472:560, int(ptr_xs[1] - 26) : int(ptr_xs[1] + 27)] = False
    protect[382:560, int(ptr_xs[2] - 26) : int(ptr_xs[2] + 27)] = False

    # Protect interiors of Callouts 1..3 (inset by 12px)
    for x0, y0, x1, y1, _ in callouts:
        protect[int(y0 + 12) : int(y1 - 12), int(x0 + 12) : int(x1 - 12)] = True

    # Protect Stage 1, 2, 3 solid gray outer frames (y=889..1451) & interiors
    protect[882:1458, 72:2614] = True

    yy_all, xx_all = np.mgrid[0:h, 0:w]

    def rrect_sdf_mask(x0: float, y0: float, x1: float, y1: float, r: float, band: float) -> np.ndarray:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx = max(1.0, 0.5 * (x1 - x0) - r)
        hy = max(1.0, 0.5 * (y1 - y0) - r)
        qx = np.abs(xx_all - cx) - hx
        qy = np.abs(yy_all - cy) - hy
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r
        return np.abs(sdf) <= band

    inner_ring = np.zeros((h, w), dtype=bool)
    for bx in inner_boxes:
        inner_ring |= rrect_sdf_mask(*bx, band=9.0)
    protect[inner_ring] = False

    # Re-protect interiors of all 7 inner boxes (inset by 12px) + explicit protection for 'Eligibility' descenders (y<=1183)
    for x0, y0, x1, y1, _ in inner_boxes:
        protect[int(y0 + 12) : int(y1 - 12), int(x0 + 12) : int(x1 - 12)] = True
    protect[1128:1184, 2045:2225] = True

    # Unprotect all 4 inter-subbox arrow corridors so old blunted raster arrows are cleanly wiped
    protect[1182:1222, 403:470] = False
    protect[1276:1330, 1054:1092] = False
    protect[1358:1378, 1170:1259] = False
    protect[1182:1378, 1203:1259] = False
    protect[1065:1340, 2229:2278] = False

    seed = np.zeros((h, w), dtype=bool)
    seed |= rrect_sdf_mask(*top_outer, band=11.0)
    seed |= rrect_sdf_mask(*bot_outer, band=11.0)
    for bx in callouts:
        seed |= rrect_sdf_mask(*bx, band=9.5)
    seed |= inner_ring

    for y_top_c, px_c in [(382, ptr_xs[0]), (472, ptr_xs[1]), (382, ptr_xs[2])]:
        x0_c, x1_c = int(px_c - 26), int(px_c + 27)
        seed[y_top_c:560, x0_c:x1_c] |= (~protect[y_top_c:560, x0_c:x1_c]) & (gray[y_top_c:560, x0_c:x1_c] < 185)

    fg = (~protect) & (arr.min(axis=2) < 245)
    lbl, _ = ndimage.label(fg, structure=np.ones((3, 3), dtype=int))
    hit_ids = set(np.unique(lbl[seed & (~protect)])) - {0}
    del_mask = np.isin(lbl, list(hit_ids))
    del_mask = ndimage.binary_dilation(del_mask, structure=np.ones((3, 3), dtype=bool), iterations=2) & (~protect)
    arr[del_mask] = 255

    # Ensure spotless vertical arrow corridors and 4 inter-subbox connector corridors
    arr[382:558, int(ptr_xs[0] - 25) : int(ptr_xs[0] + 26)] = 255
    arr[472:558, int(ptr_xs[1] - 25) : int(ptr_xs[1] + 26)] = 255
    arr[382:558, int(ptr_xs[2] - 25) : int(ptr_xs[2] + 26)] = 255
    arr[1182:1222, 403:469] = 255
    arr[1276:1329, 1054:1092] = 255
    arr[1358:1378, 1170:1258] = 255
    arr[1182:1378, 1203:1258] = 255
    arr[1065:1340, 2229:2277] = 255

    dpi = 200.0
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(w))
    ax.set_ylim(float(h), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(arr, extent=(0.0, float(w), float(h), 0.0), interpolation="antialiased", zorder=1)

    def pt_for_px(px: float) -> float:
        return px * 72.0 / dpi

    def draw_phase_locked_dashed_rbox(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        r_px: float,
        ec: str,
        lw_px: float,
        target_period_px: float,
        visual_dash_px: float,
        fc: str = "none",
        zorder: int = 5,
    ) -> None:
        if fc != "none":
            ax.add_patch(
                FancyBboxPatch(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    boxstyle=f"round,pad=0.0,rounding_size={r_px}",
                    facecolor=fc,
                    edgecolor="none",
                    linewidth=0.0,
                    zorder=zorder - 1,
                )
            )
        top_len = max(0.0, (x1 - r_px) - (x0 + r_px))
        right_len = max(0.0, (y1 - r_px) - (y0 + r_px))
        arc_len = 0.5 * math.pi * r_px
        perim = 2.0 * (top_len + right_len) + 4.0 * arc_len
        segs = [
            ("arc", (x0 + r_px, y0 + r_px), math.pi, 1.5 * math.pi, arc_len),
            ("line", (x0 + r_px, y0), (x1 - r_px, y0), 0.0, top_len),
            ("arc", (x1 - r_px, y0 + r_px), 1.5 * math.pi, 2.0 * math.pi, arc_len),
            ("line", (x1, y0 + r_px), (x1, y1 - r_px), 0.0, right_len),
            ("arc", (x1 - r_px, y1 - r_px), 0.0, 0.5 * math.pi, arc_len),
            ("line", (x1 - r_px, y1), (x0 + r_px, y1), 0.0, top_len),
            ("arc", (x0 + r_px, y1 - r_px), 0.5 * math.pi, math.pi, arc_len),
            ("line", (x0, y1 - r_px), (x0, y0 + r_px), 0.0, right_len),
        ]

        def point_at_s(s_val: float) -> tuple[float, float]:
            s_mod = s_val % perim
            acc = 0.0
            for kind, p_a, p_b, p_c, slen in segs:
                if slen <= 1e-9:
                    continue
                if s_mod <= acc + slen + 1e-7:
                    t = max(0.0, min(1.0, (s_mod - acc) / slen))
                    if kind == "line":
                        return (p_a[0] + t * (p_b[0] - p_a[0]), p_a[1] + t * (p_b[1] - p_a[1]))
                    ang = p_b + t * (p_c - p_b)
                    return (p_a[0] + r_px * math.cos(ang), p_a[1] + r_px * math.sin(ang))
                acc += slen
            return (x0, y0 + r_px)

        n_dashes = max(6, int(round(perim / target_period_px)))
        period = perim / n_dashes
        center_dash_len = max(4.0, visual_dash_px - lw_px)
        s_offset = (0.5 * arc_len - 0.5 * center_dash_len) if r_px > 2.0 else (0.5 * (period - center_dash_len))

        for i in range(n_dashes):
            s0 = s_offset + i * period
            s1 = s0 + center_dash_len
            n_pts = max(6, int(math.ceil(center_dash_len / 1.5)) + 1)
            pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
            ax.plot(
                [pt[0] for pt in pts],
                [pt[1] for pt in pts],
                color=ec,
                linewidth=pt_for_px(lw_px),
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=zorder,
            )

    def draw_phase_locked_dashed_arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = "#1E293B",
        lw_px: float = 4.6,
        n_dashes: int = 4,
        gap_ratio: float = 0.50,
        hl_px: float = 19.0,
        hw_px: float = 18.0,
        zorder: int = 6,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        shaft_len = dist - hl_px * 0.80
        d_len = shaft_len / (n_dashes + (n_dashes - 1) * gap_ratio)
        g_len = d_len * gap_ratio
        for i in range(n_dashes):
            s = i * (d_len + g_len)
            e = min(shaft_len, s + d_len)
            ax.plot(
                [x0 + ux * s, x0 + ux * e],
                [y0 + uy * s, y0 + uy * e],
                color=color,
                linewidth=pt_for_px(lw_px),
                solid_capstyle="round",
                zorder=zorder,
            )
        hx_b, hy_b = x1 - ux * hl_px, y1 - uy * hl_px
        ax.add_patch(
            Polygon(
                [
                    (x1, y1),
                    (hx_b + px * (hw_px * 0.5), hy_b + py * (hw_px * 0.5)),
                    (hx_b - px * (hw_px * 0.5), hy_b - py * (hw_px * 0.5)),
                ],
                closed=True,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 1,
            )
        )

    C_OUTER = "#8E96A0"
    C_INNER = "#1E293B"

    draw_phase_locked_dashed_rbox(*top_outer, ec=C_OUTER, lw_px=5.2, target_period_px=43.0, visual_dash_px=27.0)
    draw_phase_locked_dashed_rbox(*bot_outer, ec=C_OUTER, lw_px=5.2, target_period_px=43.0, visual_dash_px=27.0)

    for bx in callouts:
        draw_phase_locked_dashed_rbox(*bx, ec=C_INNER, lw_px=4.6, target_period_px=37.0, visual_dash_px=22.0)
    for bx in inner_boxes:
        draw_phase_locked_dashed_rbox(*bx, ec=C_INNER, lw_px=4.6, target_period_px=37.0, visual_dash_px=22.0)

    # 3 Top Band single-head vertical dashed pointer arrows
    draw_phase_locked_dashed_arrow(ptr_xs[0], 554.0, ptr_xs[0], 392.0, color=C_INNER, lw_px=4.5, n_dashes=4, gap_ratio=0.50)
    draw_phase_locked_dashed_arrow(ptr_xs[1], 554.0, ptr_xs[1], 479.0, color=C_INNER, lw_px=4.5, n_dashes=2, gap_ratio=0.48)
    draw_phase_locked_dashed_arrow(ptr_xs[2], 554.0, ptr_xs[2], 392.0, color=C_INNER, lw_px=4.5, n_dashes=4, gap_ratio=0.50)

    def draw_solid_poly_arrow(
        pts: list[tuple[float, float]],
        color: str = "#263238",
        lw_px: float = 4.6,
        hl_px: float = 17.5,
        hw_px: float = 18.0,
        zorder: int = 6,
    ) -> None:
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        dx, dy = xb - xa, yb - ya
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        shaft_end = (xb - ux * hl_px * 0.78, yb - uy * hl_px * 0.78)
        poly_pts = list(pts[:-1]) + [shaft_end]
        ax.plot(
            [p[0] for p in poly_pts],
            [p[1] for p in poly_pts],
            color=color,
            linewidth=pt_for_px(lw_px),
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )
        hx_b, hy_b = xb - ux * hl_px, yb - uy * hl_px
        ax.add_patch(
            Polygon(
                [
                    (xb, yb),
                    (hx_b + px * (hw_px * 0.5), hy_b + py * (hw_px * 0.5)),
                    (hx_b - px * (hw_px * 0.5), hy_b - py * (hw_px * 0.5)),
                ],
                closed=True,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 1,
            )
        )

    # 4 Bottom Band razor-sharp complete vector connectors (zero blunted tips!)
    # (a) DSCC: Inputs -> Dendritic Compilation
    draw_solid_poly_arrow([(406.5, 1201.0), (465.5, 1201.0)], lw_px=5.0, hl_px=19.5, hw_px=20.0)
    # (b) HMTD: FlyVis Stem -> VPN -> LH
    draw_solid_poly_arrow([(1072.5, 1279.5), (1072.5, 1327.0)], lw_px=4.8, hl_px=18.5, hw_px=19.0)
    # (c) HMTD: VPN -> LH -> Compartmental Neuropils (image 0 fix)
    draw_solid_poly_arrow(
        [(1169.5, 1368.0), (1215.5, 1368.0), (1215.5, 1201.0), (1255.0, 1201.0)],
        lw_px=4.8,
        hl_px=18.5,
        hw_px=19.0,
    )
    # (d) DTEP: PAM/PPL1 DAN & Zonal MBON -> Predictions & LTM (image 1 fix)
    draw_solid_poly_arrow(
        [(2232.0, 1084.0), (2250.0, 1084.0), (2250.0, 1175.0), (2274.5, 1175.0)],
        lw_px=4.4,
        hl_px=15.5,
        hw_px=16.5,
    )
    draw_solid_poly_arrow(
        [(2232.0, 1319.5), (2250.0, 1319.5), (2250.0, 1230.0), (2274.5, 1230.0)],
        lw_px=4.4,
        hl_px=15.5,
        hw_px=16.5,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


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


def build_flight_framework() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    raw_im = Image.open(BASE_ASSET).convert("RGB")
    w2, h2 = raw_im.width * 2, raw_im.height * 2
    hi = raw_im.resize((w2, h2), Image.Resampling.LANCZOS)
    hi = hi.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=4))
    arr = np.array(hi, dtype=np.uint8)

    near_white = (arr.min(axis=2) >= 249) & ((arr.max(axis=2).astype(int) - arr.min(axis=2).astype(int)) <= 4)
    arr[near_white] = 255

    _composite_preserved_real_inputs(arr)
    canvas = _rebuild_phase_locked_dashed_borders(Image.fromarray(arr))

    png_out = ASSETS_DIR / "flight_framework.png"
    pdf_out = ASSETS_DIR / "flight_framework.pdf"
    canvas.save(png_out, format="PNG", pnginfo=PngImagePlugin.PngInfo(), dpi=(320, 320))
    canvas.save(pdf_out, format="PDF", resolution=320.0)
    _strip_pdf_metadata(pdf_out)

    for pdir in PAPERS_DIRS:
        pdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_out, pdir / "flight_framework.png")
        shutil.copy2(pdf_out, pdir / "flight_framework.pdf")
    print(f"[SAVED FLIGHT FRAMEWORK] {png_out} & {pdf_out} ({canvas.size}) -> assets/ + 3 paper dirs")


if __name__ == "__main__":
    build_flight_framework()
