"""Render two rectified views of a printed target behind an opaque, textured spot.

The two surfaces have independent depth. All surface coordinates are expressed
as projected pixels of the left camera. The right sensor ray at (x,y) sees a
surface sample at (x+fB/Z,y). No estimator is called while rendering the pair.
"""

import math

import numpy as np
from PIL import Image, ImageDraw


def printed_board(shape, probe, rng):
    """Print a star inside a dark disk on a textured, non-repeating target."""
    h, w = shape
    canvas = Image.new("RGB", (w, h), (216, 222, 202))
    draw = ImageDraw.Draw(canvas)
    ink, line, paper = (38, 66, 76), (75, 103, 107), (246, 234, 202)
    teal, orange = (52, 140, 140), (207, 98, 64)
    draw.rounded_rectangle((24, 22, w - 25, h - 23), 15, fill=ink)
    draw.rounded_rectangle((36, 34, w - 37, h - 35), 11, fill=paper)
    for x in range(52, w - 40, 20):
        draw.line((x, 43, x, h - 43), fill=(222, 216, 187))
    for y in range(52, h - 37, 20):
        draw.line((43, y, w - 43, y), fill=(222, 216, 187))

    # A set of asymmetric bars, registration marks and targets gives stereo
    # patches useful structure away from the central test point as well.
    for i, width in enumerate((83, 45, 121)):
        y = 88 + i * 12
        draw.rectangle((74, y, 74 + width, y + 5), fill=(teal, line, orange)[i])
    for x, y, r in ((102, 207, 21), (487, 112, 15), (537, 335, 27)):
        draw.ellipse((x-r, y-r, x+r, y+r), fill=paper, outline=line, width=3)
        draw.line((x-r-7, y, x+r+7, y), fill=ink, width=2)
        draw.line((x, y-r-7, x, y+r+7), fill=ink, width=2)
    draw.line([(65, 350), (142, 350), (209, 283), (268, 283), (311, 240),
               (421, 240), (471, 190), (573, 190)], fill=teal, width=9)
    draw.line([(66, 379), (199, 379), (243, 335), (339, 335), (382, 292),
               (440, 292)], fill=orange, width=5)
    draw.line([(85, 153), (175, 153), (218, 195), (260, 195)],
              fill=line, width=4)
    for i in range(23):
        x = 335 + 10 * i
        length = (7, 14, 9, 19, 11)[i % 5]
        draw.line((x, 377, x, 377 + length), fill=line, width=2)

    cx, cy = probe
    r = 21
    draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(30, 65, 85),
                 outline=(33, 118, 125), width=3)
    star = []
    for k in range(10):
        angle = -math.pi / 2 + k * math.pi / 5
        radius = 16 if k % 2 == 0 else 7
        star.append((round(cx + radius * math.cos(angle)), round(cy + radius * math.sin(angle))))
    draw.polygon(star, fill=(255, 201, 50))
    y, x = np.indices((h, w), dtype=np.float32)
    grain = rng.normal(0, 6.0, (h, w))
    grain += 3.0 * np.sin(0.041*x + 0.026*y) + 2.0 * np.cos(0.019*x - 0.043*y)
    return np.clip(np.asarray(canvas, dtype=np.float32) + grain[..., None], 0, 255)


def spot_texture(shape, rng):
    h, w = shape
    y, x = np.indices((h, w), dtype=np.float32)
    grain = rng.normal(0, 17.0, (h, w))
    grain += 15.0 * np.sin(0.28*x + 0.16*y + 1.3*np.sin(0.13*y))
    grain += 9.0 * np.cos(0.19*x - 0.38*y)
    return np.clip(np.array((150, 84, 51)) + grain[..., None], 0, 255)


def spot_mask(x, y, center, radii):
    dx = (x - center[0]) / radii[0]
    dy = (y - center[1]) / radii[1]
    phi = np.arctan2(dy, dx)
    boundary = 1 + 0.065*np.sin(3*phi + 0.3) + 0.05*np.cos(5*phi - 0.4)
    return dx*dx + dy*dy <= boundary*boundary


def sample_plane(surface, width, shift):
    """Bilinear sampling along scanlines, with an extended canvas at the right."""
    start = math.floor(shift)
    fraction = shift - start
    first = surface[:, start:start + width]
    if fraction:
        other = surface[:, start + 1:start + 1 + width]
        first = first * (1 - fraction) + other * fraction
    return np.rint(first).astype(np.uint8)


def make_scene(config):
    """Return uint8 RGB observations and clean GT, and boolean true spot masks."""
    w, h = config["width"], config["height"]
    cx, cy = config["probe_xy"]
    fb = config["focal_px"] * config["baseline_m"]
    d_bg = fb / config["background_depth_m"]
    d_glass = fb / config["glass_depth_m"]
    if not (0 < d_bg < d_glass < w):
        raise ValueError("Expected a nearer common glass plane and a visible stereo overlap")
    # Separate stateless streams keep the glass appearance independent of the
    # number of random pixels in the printed background.
    board_rng, glass_rng = [np.random.Generator(np.random.PCG64(s))
                            for s in np.random.SeedSequence(config["seed"]).spawn(2)]
    board = printed_board((h, w + math.ceil(d_bg) + 1), (cx, cy), board_rng)
    glass = spot_texture((h, w + math.ceil(d_glass) + 1), glass_rng)
    y, x = np.indices((h, w), dtype=np.float32)
    result = {}
    for view, bg_shift, glass_shift in (("left", 0., 0.), ("right", d_bg, d_glass)):
        clean = sample_plane(board, w, bg_shift)
        mask = spot_mask(x + glass_shift, y, (cx, cy), config["spot_radius_xy"])
        result["clean_" + view] = clean
        result["mask_" + view] = mask
        result[view] = np.where(mask[..., None], sample_plane(glass, w, glass_shift), clean)
    return result
