#!/usr/bin/env python3
"""Build publication-ready 300-DPI `flight_framework.{png,pdf}` from the native
AI-generated diagram (`assets/flight_native_image_base.jpg`), applying only the
5 zoomed-audit micro-typography & matrix-tile repairs while keeping all clean panels untouched.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "assets"
BASE_IMG = OUT_DIR / "flight_native_image_base.jpg"


def _draw_math_sub_patch(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    main_text: str,
    sub_text: str = "",
    suffix_text: str = "",
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    fg_rgb: tuple[int, int, int] = (24, 30, 40),
    main_px: int = 10,
    sub_px: int = 8,
    align: str = "center",
) -> None:
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    aa = 4
    hi = Image.new("RGB", (pw * aa, ph * aa), bg_rgb)
    draw = ImageDraw.Draw(hi)
    font_path = r"C:\Windows\Fonts\arial.ttf"
    f_main = ImageFont.truetype(font_path, main_px * aa)
    f_sub = ImageFont.truetype(font_path, sub_px * aa)

    w1 = draw.textlength(main_text, font=f_main) if main_text else 0.0
    w2 = draw.textlength(sub_text, font=f_sub) if sub_text else 0.0
    w3 = draw.textlength(suffix_text, font=f_main) if suffix_text else 0.0
    tot_w = w1 + w2 + w3
    cx = 2.0 * aa if align == "left" else 0.5 * (pw * aa - tot_w)
    cy = 0.48 * ph * aa

    if main_text:
        draw.text((cx, cy), main_text, fill=fg_rgb, font=f_main, anchor="lm")
        cx += w1
    if sub_text:
        draw.text((cx, cy + 0.22 * main_px * aa), sub_text, fill=fg_rgb, font=f_sub, anchor="lm")
        cx += w2
    if suffix_text:
        draw.text((cx, cy), suffix_text, fill=fg_rgb, font=f_main, anchor="lm")

    canvas.paste(hi.resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0))


def main() -> int:
    if not BASE_IMG.exists():
        raise FileNotFoundError(f"Missing native base image: {BASE_IMG}")

    raw_im = Image.open(BASE_IMG).convert("RGB")
    raw = np.asarray(raw_im)
    arr = raw.copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # 3a. Clean solid fills inside the 6 diagonal colored cells of the 6x6 `Compiled W_eff` matrix
    diag_cells = [
        (354, 608, 361, 615, (64, 148, 162)),
        (363, 617, 370, 624, (64, 148, 162)),
        (372, 626, 379, 633, (218, 118, 98)),
        (381, 635, 389, 643, (218, 118, 98)),
        (391, 645, 398, 652, (218, 118, 98)),
        (400, 654, 407, 661, (218, 118, 98)),
    ]
    for cx0, cy0, cx1, cy1, rgb in diag_cells:
        cell = arr[cy0 : cy1 + 1, cx0 : cx1 + 1]
        not_border = cell.mean(axis=2) > 105
        cell[not_border] = np.array(rgb, dtype=np.uint8)

    canvas = Image.fromarray(arr)

    # 1. Stage 1 `(139k Neurons)` (`y=668..677, x=104..168`)
    _draw_math_sub_patch(canvas, (96, 666, 178, 680), "(139k Neurons)", main_px=10)

    # 2. Stage 1 `1/(1 + g_L)` (`y=585..599, x=353..409`)
    _draw_math_sub_patch(canvas, (353, 585, 409, 599), "1/(1 + g", "L", ")", main_px=11, sub_px=8)

    # 3b. Stage 1 `Compiled W_eff` (`x>=339` preserves `Proximal / Distal L2` on left, `x<=421` stays inside dashed border)
    _draw_math_sub_patch(canvas, (339, 666, 421, 680), "Compiled W", "eff", "", main_px=10, sub_px=8)

    # 4. Stage 3 `PAM / PPL1 delta_DA` (`x>=993` keeps red spike peak untouched!)
    _draw_math_sub_patch(canvas, (993, 513, 1068, 529), "PAM / PPL1 \u03b4", "DA", "", main_px=10, sub_px=7)

    # 5a. Stage 3 middle pill `[alpha'beta']` (`y=624..638, x=983..1008` strictly inside pill borders!)
    pill_bg = tuple(int(v) for v in np.median(raw[625:636, 982:984], axis=(0, 1)))
    _draw_math_sub_patch(canvas, (983, 624, 1008, 638), "[\u03b1'\u03b2']", bg_rgb=pill_bg, main_px=9)

    # 5b. Stage 3 `Omega_z Cosine Homeostasis` (`y=670..679, x=924..1068`, strictly inside card border x=918..1075)
    _draw_math_sub_patch(canvas, (924, 668, 1068, 681), "\u03a9", "z", " Cosine Homeostasis", main_px=10, sub_px=7)

    # Clean 2x publication upscale (2688 x 1512 @ 300 DPI)
    out_w, out_h = canvas.width * 2, canvas.height * 2
    hi_im = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    hi_im = hi_im.filter(ImageFilter.UnsharpMask(radius=0.9, percent=75, threshold=3))

    hi_arr = np.asarray(hi_im).copy()
    mx = hi_arr.max(axis=2).astype(np.int32)
    mn = hi_arr.min(axis=2).astype(np.int32)
    hi_arr[(mn >= 250) & ((mx - mn) <= 4)] = 255
    final_im = Image.fromarray(hi_arr)

    dpi = 300
    out_png = OUT_DIR / "flight_framework.png"
    out_pdf = OUT_DIR / "flight_framework.pdf"
    final_im.save(out_png, format="PNG", optimize=True, dpi=(dpi, dpi))
    final_im.save(out_pdf, format="PDF", resolution=float(dpi))

    for venue in ("iccv2027", "icml2027", "neurips2027"):
        vf = REPO / "papers" / venue / "figures"
        if vf.exists():
            shutil.copy2(out_png, vf / "flight_framework.png")
            shutil.copy2(out_pdf, vf / "flight_framework.pdf")

    print(f"Saved & synced polished native FLIGHT framework: {out_png} ({final_im.size} @ {dpi} DPI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
