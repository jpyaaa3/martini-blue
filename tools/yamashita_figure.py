"""Render the measured stereo pair, source lookup and clean-reference comparison."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INK = "#183044"
MUTED = "#425A6C"
PAPER = "#F5F8FA"
GLASS = "#FF865B"
DONOR = "#37E2D1"
HIT, MISS, EXTRA = (36, 155, 125), (239, 155, 52), (168, 90, 174)


def font(size, bold=False):
    names = (["segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial Bold"]
             if bold else ["segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf", "Arial"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def mark(draw, xy, color, kind):
    x, y = xy
    if kind == "ring":
        box = (x - 14, y - 14, x + 14, y + 14)
        draw.ellipse(box, outline="#122036", width=6)
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), outline=color, width=3)
    elif kind == "diamond":
        diamond = [(x, y-12), (x+12, y), (x, y+12), (x-12, y), (x, y-12)]
        draw.line(diamond, fill="#122036", width=6)
        draw.line(diamond, fill=color, width=3)
    else:
        for dx, dy in ((1, 0), (0, 1)):
            for sign in (-1, 1):
                ends = (x + 6*dx*sign, y + 6*dy*sign, x + 16*dx*sign, y + 16*dy*sign)
                draw.line(ends, fill="#122036", width=6)
                draw.line(ends, fill=color, width=3)


def render_figure(path, *, left, right, clean, restored, true_mask, detected,
                  point, donor, calib_glass_shift, bg_est, metrics=None):
    """Save a PNG figure; MAE is computed on all true left-mask pixels, in 8-bit RGB."""
    images = [np.asarray(a) for a in (left, right, clean, restored)]
    if any(a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 for a in images):
        raise ValueError("Figure expects H x W x 3 uint8 RGB images")
    lrgb, rrgb, gt, out = images
    truth, pred = np.asarray(true_mask, bool), np.asarray(detected, bool)
    h, w = lrgb.shape[:2]
    if (any(a.shape != lrgb.shape for a in images) or truth.shape != (h, w)
            or pred.shape != (h, w) or not truth.any()):
        raise ValueError("Unequal image/mask sizes or empty left truth mask")
    px, py = map(int, point)
    dx, dy = map(int, donor)
    expected = (metrics or {}).get("probe", {}).get("true_right_background_xy")
    show_expected = expected is not None and abs(float(expected[0]) - dx) > 1.0
    glass_x = px - float(calib_glass_shift)
    if not (0 <= px < w and 0 <= py < h and 0 <= dx < w and 0 <= dy < h):
        raise ValueError("Probe and observed donor must be in bounds")

    mask_image = np.full((h, w, 3), (29, 45, 61), dtype=np.uint8)
    mask_image[truth & pred] = HIT
    mask_image[truth & ~pred] = MISS
    mask_image[~truth & pred] = EXTRA
    overlap = np.count_nonzero(truth & pred) / np.count_nonzero(truth | pred)
    dirty_error = np.abs(lrgb[truth].astype(float) - gt[truth]).mean()
    output_error = np.abs(out[truth].astype(float) - gt[truth]).mean()

    width = 1560
    margin, gutter = 44, 24
    panel_w = (width - 2*margin - gutter) // 2
    panel_h = int(round(h * panel_w / w))
    starts = (margin, width - margin - panel_w)
    im_y = 160
    note_y = im_y + panel_h + 15
    detail_header = note_y + 66
    detail_label = detail_header + 57
    tile_y = detail_label + 36
    tile_gap = 15
    tile_w = (width - 2*margin - 4*tile_gap) // 5
    tile_h = tile_w
    legend_y = tile_y + tile_h + 18
    footer_y = legend_y + 46
    canvas = Image.new("RGB", (width, footer_y + 75), PAPER)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, s, size, color=INK, bold=False):
        draw.text((x, y), s, font=font(size, bold), fill=color, anchor="lt")

    label(margin, 24, "Stereo restoration of a hidden pattern", 41, bold=True)
    label(margin, 82, f"Rectified synthetic stereo   /   {w} × {h} px per camera   /   "
          "Left image is the restoration target", 22, MUTED)
    draw.line((margin, 121, width - margin, 121), fill="#C5D3DB", width=2)
    label(starts[0], 132, "Left camera", 23, bold=True)
    label(starts[1], 132, "Right camera", 23, bold=True)
    for i, obs in enumerate((lrgb, rrgb)):
        panel = Image.fromarray(obs).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(panel, (starts[i], im_y))
        draw.rectangle((starts[i]-1, im_y-1, starts[i]+panel_w, im_y+panel_h),
                       outline="#ADBDC8", width=1)

    def location(side, x, y):
        return (round(starts[side] + (x + 0.5) * panel_w / w),
                round(im_y + (y + 0.5) * panel_h / h))

    mark(draw, location(0, px, py), GLASS, "ring")
    mark(draw, location(1, glass_x, py), GLASS, "ring")
    mark(draw, location(1, dx, dy), DONOR, "cross")
    if show_expected:
        mark(draw, location(1, *expected), "#FFD35D", "diamond")
    mark(draw, (starts[0]+15, note_y+11), GLASS, "ring")
    label(starts[0]+40, note_y, f"Occluded target ({px}, {py})", 21)
    mark(draw, (starts[1]+15, note_y+11), GLASS, "ring")
    label(starts[1]+40, note_y, f"Glass x = {glass_x:.1f}", 19)
    mark(draw, (starts[1]+184, note_y+11), DONOR, "cross")
    label(starts[1]+207, note_y, f"Selected donor ({dx}, {dy})", 19)
    if show_expected:
        mark(draw, (starts[1]+448, note_y+11), "#FFD35D", "diamond")
        label(starts[1]+473, note_y, f"Expected x = {expected[0]:g}", 19)
    draw.line((margin, detail_header-19, width-margin, detail_header-19), fill="#C5D3DB", width=2)
    label(margin, detail_header, "Corresponding detail crops", 30, bold=True)

    # Equal-size integer pixel crops, centred independently at the target and actual donor.
    yy, xx = np.nonzero(truth)
    radius = int(max(46, px-xx.min()+8, xx.max()-px+8, py-yy.min()+8, yy.max()-py+8))
    label(margin+459, detail_header+6,
          f"{2*radius+1} × {2*radius+1} px each   /   centers follow the left target or selected right donor",
          19, MUTED)

    tiles = (("Left input", lrgb, (px, py)), ("Selected right donor", rrgb, (dx, dy)),
             ("Left restored", out, (px, py)), ("Clean reference", gt, (px, py)),
             ("Left detection mask", mask_image, (px, py)))
    for i, (title, arr, center) in enumerate(tiles):
        x = margin + i*(tile_w+tile_gap)
        cx, cy = center
        label(x, detail_label, title, 23, bold=True)
        patch = Image.fromarray(arr).crop((cx-radius, cy-radius, cx+radius+1, cy+radius+1))
        patch = patch.resize((tile_w, tile_h), Image.Resampling.NEAREST)
        canvas.paste(patch, (x, tile_y))
        draw.rectangle((x-1, tile_y-1, x+tile_w, tile_y+tile_h), outline="#ADBDC8")

    label(margin, legend_y, f"Glass shift {calib_glass_shift:.2f} px", 20)
    label(margin+267, legend_y, f"Estimated background shift {float(bg_est):.2f} px", 20)
    legend_x = margin+803
    label(legend_x, legend_y, "Mask", 20, bold=True)
    for offset, color, name in ((72, HIT, "Detected"), (229, MISS, "Missed"), (364, EXTRA, "False positive")):
        x = legend_x+offset
        draw.rounded_rectangle((x, legend_y+2, x+16, legend_y+18), radius=3, fill=color)
        label(x+23, legend_y, name, 19)

    draw.rectangle((0, footer_y, width-1, canvas.height-1), fill=INK)
    label(margin, footer_y+24, f"Masked RGB MAE (0–255)     {dirty_error:.2f}  →  {output_error:.2f}",
          24, "#FFFFFF", bold=True)
    label(width//2+10, footer_y+24, f"Left-mask IoU     {overlap:.3f}", 24, "#FFFFFF", bold=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")
