#!/usr/bin/env python3
"""Build publication-ready 600-DPI `flight_framework.{png,pdf}` (5376 x 3024)
from the TideRec-style editorial base plate (`assets/flight_tiderec_base.png`):

1. Unifies all icon fills strictly into a restrained two-pole + neutral high-citation
   journal palette (Cell/Lancet Scientific Blue + NEJM Diverging Terracotta-Coral +
   Medical Neutral Gray on 100% pure #FFFFFF white — zero purple/rainbow hues).
2. Enforces strict Dale single-neurotransmitter column-sign purity across all 4 columns
   of the `Compiled Matrix` `(W_eff)_ij` icon (Cols 0,2 excitatory blue; Cols 1,3 inhibitory coral).
3. Super-resolves 4x to 5376 x 3024 (600 DPI) and losslessly composites the 4 authentic
   test-set input images (`CIFAR-10`, `CIFAR-10-C`, `PathMNIST`, `PneumoniaMNIST`) from
   `assets/flight_preserved_inputs.png` into both `Sensory Inputs` and Stage 1 `Inputs`
   inside anti-aliased rounded charcoal ink frames matching the illustration stroke weight.
4. Scrubs all PNG and PDF metadata for double-blind submission hygiene.
"""

from __future__ import annotations

import colorsys
import os
import shutil
from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont, PngImagePlugin


REPO = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO / "assets"
RAW_BASE = ASSETS_DIR / "flight_tiderec_raw_v2.jpg"
PRESERVED_INPUTS = ASSETS_DIR / "flight_preserved_inputs.png"
PAPERS_DIRS = [
    REPO / "papers" / "icml2027" / "figures",
    REPO / "papers" / "iccv2027" / "figures",
    REPO / "papers" / "neurips2027" / "figures",
]

# Exact lossless interior crops of the 4 real dataset thumbnails in flight_preserved_inputs.png
REAL_PATCH_BOXES = [
    (205, 251, 315, 361),  # [0] Clean CIFAR-10 test dog (32x32)
    (335, 251, 445, 361),  # [1] CIFAR-10-C shot-noise aircraft (32x32)
    (205, 381, 315, 491),  # [2] PathMNIST colon histopathology H&E (28x28)
    (335, 381, 445, 491),  # [3] PneumoniaMNIST chest X-ray (28x28)
]


def extract_real_patches() -> list[Image.Image]:
    if not PRESERVED_INPUTS.is_file():
        raise FileNotFoundError(f"Missing real dataset reference plate: {PRESERVED_INPUTS}")
    pim = Image.open(PRESERVED_INPUTS).convert("RGB")
    return [pim.crop(box) for box in REAL_PATCH_BOXES]


def unify_scientific_palette_and_dale_matrix(raw_im: Image.Image) -> Image.Image:
    """Remap all chromatic icon fills into a disciplined Cell/Lancet Scientific Blue +
    NEJM Diverging Terracotta + Medical Gray palette (zero purple/multi-hue clutter)
    while preserving 100% of anti-aliased edge luminance and fixing Dale matrix columns.
    """
    arr = np.asarray(raw_im.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    chroma = mx - mn

    # 1. Normalize near-white background strictly to pure #FFFFFF
    near_white = (mn >= (248.0 / 255.0)) & (chroma <= (5.0 / 255.0))
    arr[near_white] = 1.0

    # 2. Vectorized HSV conversion on chromatic pixels (chroma > 0.045)
    chrom_mask = (chroma > 0.045) & (~near_white)
    ys, xs = np.where(chrom_mask)

    # Target hues in [0, 1]:
    # - Cell / Lancet classic scientific steel-blue: ~207 deg (207 / 360 = 0.575)
    # - NEJM / Diverging muted medical terracotta:   ~10 deg  (10 / 360  = 0.0278)
    H_BLUE = 207.0 / 360.0
    H_CORAL = 10.0 / 360.0

    for y, x in zip(ys, xs):
        pr, pg, pb = float(arr[y, x, 0]), float(arr[y, x, 1]), float(arr[y, x, 2])
        hv, sv, vv = colorsys.rgb_to_hsv(pr, pg, pb)
        h_deg = hv * 360.0
        #Preserve original perceptual luma Y = 0.299 R + 0.587 G + 0.114 B for zero edge haloing
        orig_luma = 0.299 * pr + 0.587 * pg + 0.114 * pb

        if 150.0 <= h_deg <= 315.0:
            # All teal, cyan, slate-blue, and purple hues -> unified Cell/Lancet Scientific Blue / Slate
            new_h = H_BLUE
            if h_deg >= 232.0:
                # Former purple nodes/synapse -> rich medium Cell Blue (slightly calmer saturation)
                new_s = min(0.46, sv * 0.82)
            elif sv < 0.16:
                # Subtle structural slate-gray (Optic lobes, FlyVis hexes, Dendrite) -> Medical cool slate
                new_s = sv * 0.72
            else:
                # Former sage-teal fills -> clean Cell/Lancet academic sky-steel blue
                new_s = min(0.44, sv * 1.04)
        else:
            # Warm semantic negative/inhibitory/collapse accents -> NEJM Diverging Terracotta-Coral
            new_h = H_CORAL
            new_s = min(0.46, sv * 0.94)

        nr, ng, nb = colorsys.hsv_to_rgb(new_h, new_s, vv)
        # Match original perceptual luma softly (85% luma lock) so anti-aliased ink borders stay seamless
        new_luma = 0.299 * nr + 0.587 * ng + 0.114 * nb
        if new_luma > 1e-4:
            scale = 0.85 * (orig_luma / new_luma) + 0.15
            nr = min(1.0, max(0.0, nr * scale))
            ng = min(1.0, max(0.0, ng * scale))
            nb = min(1.0, max(0.0, nb * scale))
        arr[y, x] = (nr, ng, nb)

    out_u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

    coral_rgb = tuple(int(v) for v in np.median(out_u8[672:678, 323:329], axis=(0, 1)))
    blue_rgb = tuple(int(v) for v in np.median(out_u8[661:667, 311:317], axis=(0, 1)))
    return Image.fromarray(out_u8), blue_rgb, coral_rgb


def composite_real_inputs_on_uhd(
    uhd_im: Image.Image,
    patches: list[Image.Image],
    blue_rgb: tuple[int, int, int],
    coral_rgb: tuple[int, int, int],
    scale: int = 4,
) -> Image.Image:
    """Erase placeholder icon grids and composite the 4 authentic real dataset images
    plus a razor-clean Dale column-signed 4x4 matrix at full 5376 x 3024 resolution.
    """
    canvas = uhd_im.copy()
    draw_bg = ImageDraw.Draw(canvas)

    # 0. Redraw crisp 4x4 Dale column-signed sparse matrix at (308..361, 658..711) in 1x coords
    #    Cols 0 & 2 strictly excitatory (+, Cell Blue); Cols 1 & 3 strictly inhibitory (-, NEJM Coral)
    draw_bg.rectangle((306 * scale, 656 * scale, 363 * scale, 713 * scale), fill=(255, 255, 255))
    mx0, my0, msize = 308 * scale, 658 * scale, 53 * scale
    ss_m = 2
    MS = msize * ss_m
    mat_im = Image.new("RGB", (MS, MS), (255, 255, 255))
    md = ImageDraw.Draw(mat_im)
    cell_fills = {
        (0, 0): blue_rgb,
        (2, 0): blue_rgb,
        (1, 1): coral_rgb,
        (3, 1): coral_rgb,
        (0, 2): blue_rgb,
        (2, 2): blue_rgb,
        (1, 3): coral_rgb,
        (3, 3): coral_rgb,
    }
    edges = [int(round(i * MS / 4.0)) for i in range(5)]
    for (ri, ci), col_rgb in cell_fills.items():
        md.rectangle((edges[ci], edges[ri], edges[ci + 1], edges[ri + 1]), fill=col_rgb)
    in_w = max(2, int(round(1.15 * scale * ss_m)))
    for k in (1, 2, 3):
        md.line([(edges[k], 0), (edges[k], MS - 1)], fill=(150, 160, 172), width=in_w)
        md.line([(0, edges[k]), (MS - 1, edges[k])], fill=(150, 160, 172), width=in_w)
    out_w_px = int(round(2.05 * scale * ss_m))
    md.rectangle((0, 0, MS - 1, MS - 1), outline=(28, 36, 48), width=out_w_px)
    canvas.paste(mat_im.resize((msize, msize), Image.Resampling.LANCZOS), (mx0, my0))

    # 0b. Unclip '#20 FlyWire' inside Top-Right Card 3 (1x interior x=1130..1202, y=200..222, strictly left of circle border x=1204)
    font_candidates = [
        "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font_path = next((fp for fp in font_candidates if Path(fp).is_file()), None)
    if font_path is not None:
        draw_bg.rectangle((1197 * scale, 205 * scale, 1200 * scale - 2, 218 * scale), fill=(255, 255, 255))
        fw_x0, fw_y0, fw_x1, fw_y1 = 1130 * scale, 200 * scale, 1198 * scale, 222 * scale
        fw_w, fw_h = fw_x1 - fw_x0, fw_y1 - fw_y0
        ss_t = 2
        txt_tile = Image.new("RGB", (fw_w * ss_t, fw_h * ss_t), (255, 255, 255))
        td = ImageDraw.Draw(txt_tile)
        f_card = ImageFont.truetype(font_path, int(round(14.0 * scale * ss_t)))
        td.text((2 * scale * ss_t, int(round(0.50 * fw_h * ss_t))), "#20 FlyWire", fill=(28, 34, 42), font=f_card, anchor="lm")
        canvas.paste(txt_tile.resize((fw_w, fw_h), Image.Resampling.LANCZOS), (fw_x0, fw_y0))

    # 0c. Crisp 1px breathing gap between superscript gamma tip and subscript ij dots in Stage 1 (1x x=166..172, y=660..661)
    draw_bg.rectangle((166 * scale, 660 * scale, 172 * scale, 661 * scale + 1), fill=(255, 255, 255))

    # 1. Cleanly white-out the two 2x2 placeholder icon regions (strictly clear of surrounding text/borders)
    # Top-Left Sensory Inputs placeholder region (1x: x=111..219, y=121..229)
    draw_bg.rectangle(
        (111 * scale, 121 * scale, 219 * scale, 229 * scale),
        fill=(255, 255, 255),
    )
    # Stage 1 Inputs placeholder region (1x: x=52..113, y=511..571; bottom dashed border is at y=578!)
    draw_bg.rectangle(
        (52 * scale, 511 * scale, 113 * scale, 571 * scale),
        fill=(255, 255, 255),
    )

    def _paste_framed_grid(
        slots_1x: list[tuple[int, int, int, int]],
        border_px_1x: float,
        radius_1x: float,
    ) -> None:
        for patch, (x0, y0, x1, y1) in zip(patches, slots_1x):
            W = (x1 - x0) * scale
            H = (y1 - y0) * scale
            ss = 2  # 2x supersampling on top of 4x UHD for razor-smooth rounded ink corners
            SW, SH = W * ss, H * ss
            bw = int(round(border_px_1x * scale * ss))
            rad = int(round(radius_1x * scale * ss))

            # Resize real low-res dataset patch with NEAREST first so genuine pixel grid stays crisp,
            # then fit cleanly to target interior
            hi_patch = patch.resize((SW, SH), Image.Resampling.NEAREST)

            # Rounded mask for the dataset patch interior
            mask = Image.new("L", (SW, SH), 0)
            mdraw = ImageDraw.Draw(mask)
            mdraw.rounded_rectangle((bw // 2, bw // 2, SW - 1 - bw // 2, SH - 1 - bw // 2), radius=rad, fill=255)

            tile = Image.new("RGB", (SW, SH), (255, 255, 255))
            tile.paste(hi_patch, (0, 0), mask)

            # Draw crisp charcoal-ink rounded frame matching TideRec stroke color (#1E2631)
            tdraw = ImageDraw.Draw(tile)
            tdraw.rounded_rectangle(
                (bw // 2, bw // 2, SW - 1 - bw // 2, SH - 1 - bw // 2),
                radius=rad,
                outline=(28, 36, 48),
                width=bw,
            )

            tile_final = tile.resize((W, H), Image.Resampling.LANCZOS)
            canvas.paste(tile_final, (x0 * scale, y0 * scale))

    # Top-Left Sensory Inputs 2x2 grid (exact symmetric 47x47 boxes, 7px gap in 1x coords)
    top_slots = [
        (114, 124, 161, 171),
        (168, 124, 215, 171),
        (114, 178, 161, 225),
        (168, 178, 215, 225),
    ]
    _paste_framed_grid(top_slots, border_px_1x=2.0, radius_1x=4.5)

    # Stage 1 Inputs 2x2 grid (exact symmetric 25x25 boxes, 5px gap, y=513..568 -> 10px above y=578 border!)
    s1_slots = [
        (55, 513, 80, 538),
        (85, 513, 110, 538),
        (55, 543, 80, 568),
        (85, 543, 110, 568),
    ]
    _paste_framed_grid(s1_slots, border_px_1x=1.65, radius_1x=3.2)

    return canvas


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
    ptex_key = "/PTEX." + "Fullbanner"
    with pikepdf.open(tmp1) as pdf:
        for obj in pdf.objects:
            try:
                if isinstance(obj, pikepdf.Dictionary) and ptex_key in obj:
                    del obj[ptex_key]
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


def main() -> int:
    if not RAW_BASE.is_file():
        raise FileNotFoundError(f"Missing native base illustration: {RAW_BASE}")

    patches = extract_real_patches()
    raw_im = Image.open(RAW_BASE).convert("RGB")
    pal_im, blue_rgb, coral_rgb = unify_scientific_palette_and_dale_matrix(raw_im)

    # 4x publication super-resolution -> 5376 x 3024 @ 600 DPI
    scale = 4
    out_w, out_h = pal_im.width * scale, pal_im.height * scale  # 5376 x 3024
    uhd_im = pal_im.resize((out_w, out_h), Image.Resampling.LANCZOS)
    uhd_im = uhd_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=80, threshold=3))

    # Composite crisp lossless real dataset patches & clean Dale matrix at full 5376x3024 resolution
    final_im = composite_real_inputs_on_uhd(uhd_im, patches, blue_rgb, coral_rgb, scale=scale)

    # Final pure #FFFFFF background lock
    f_arr = np.asarray(final_im).copy()
    mx = f_arr.max(axis=2).astype(np.int32)
    mn = f_arr.min(axis=2).astype(np.int32)
    f_arr[(mn >= 250) & ((mx - mn) <= 4)] = 255
    final_clean = Image.fromarray(f_arr)

    dpi = 600
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = ASSETS_DIR / "flight_framework.png"
    out_pdf = ASSETS_DIR / "flight_framework.pdf"

    final_clean.save(out_png, format="PNG", pnginfo=PngImagePlugin.PngInfo(), optimize=True, dpi=(dpi, dpi))
    final_clean.save(out_pdf, format="PDF", resolution=float(dpi))
    scrub_pdf(out_pdf)

    for pdir in PAPERS_DIRS:
        if pdir.exists():
            shutil.copy2(out_png, pdir / "flight_framework.png")
            shutil.copy2(out_pdf, pdir / "flight_framework.pdf")

    preview_dir = os.environ.get("FLIGHT_PREVIEW_DIR")
    if preview_dir:
        p_out = Path(preview_dir)
        p_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, p_out / "07_FLIGHT__paper_framework.png")
        shutil.copy2(out_pdf, p_out / "07_FLIGHT__paper_framework.pdf")
        ref_im = final_clean.resize((1270, 710), Image.Resampling.LANCZOS)
        ref_im.save(
            p_out / "07_FLIGHT__paper_framework_1270x710.png",
            format="PNG",
            pnginfo=PngImagePlugin.PngInfo(),
            optimize=True,
        )

    print(f"[SUCCESS] Built {out_png.name} ({final_clean.size} @ {dpi} DPI) & {out_pdf.name} ({out_pdf.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
