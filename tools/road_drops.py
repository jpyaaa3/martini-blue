"""Seeded thin-lens-style raindrop perturbation of an observed RGB image.

The cap gradients displace samples of the same photograph. Edge shading and a
small directional highlight approximate surface appearance. This image-space
model is not a calibrated optical simulation or an implementation of ROLE.
"""

import hashlib
import math

import numpy as np


def _sample(rgb, x, y):
    h, w = rgb.shape[:2]
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    ix, iy = x.astype(np.intp), y.astype(np.intp)
    jx, jy = np.minimum(ix + 1, w - 1), np.minimum(iy + 1, h - 1)
    tx, ty = (x - ix)[..., None], (y - iy)[..., None]
    top = (1 - tx) * rgb[iy, ix] + tx * rgb[iy, jx]
    bottom = (1 - tx) * rgb[jy, ix] + tx * rgb[jy, jx]
    return (1 - ty) * top + ty * bottom


def contaminate(left_rgb, frame_id, *, side="L", diagnostics=None, coverage_pct=10):
    """Return a new uint8 RGB, evaluation mask, and JSON-safe rendering metadata.

    If supplied, diagnostics receives float32 spatial strength and source-lookup
    displacement magnitude maps. Each pixel outside the returned mask equals the
    original pixel. The function only reads the left photograph.
    """
    rgb = np.asarray(left_rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected an H x W x 3 uint8 RGB photograph")
    h, w = rgb.shape[:2]
    if min(h, w) < 64:
        raise ValueError("a frame must be at least 64 x 64")
    roi_w, roi_h = w - w % 4, h - h % 4
    area = roi_w * roi_h
    if coverage_pct not in (5, 10, 15):
        raise ValueError("Supported coverage percentages are 5, 10 and 15")
    fraction = coverage_pct / 100
    target = fraction * area
    identifier = f"v1|{frame_id}|water|{coverage_pct}|{side}|0"
    seed = int.from_bytes(hashlib.sha256(identifier.encode("utf-8")).digest()[:8], "big")
    rng = np.random.Generator(np.random.PCG64(seed))
    dirty = rgb.copy()
    mask = np.zeros((h, w), dtype=bool)
    if diagnostics is not None:
        diagnostics["strength"] = np.zeros((h, w), dtype=np.float32)
        diagnostics["displacement_px"] = np.zeros((h, w), dtype=np.float32)
    shapes = []
    covered = 0
    scale = min(h / 800.0, w / 1758.0)
    for attempt in range(1, 4001):
        if covered >= target - 0.0007 * area:
            break
        ratio = rng.uniform(0.77, 1.38)
        radius = min(rng.uniform(13.0, 44.0) * scale, math.sqrt((target - covered) / (math.pi * ratio)))
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        angle = rng.uniform(-0.65, 0.65)
        rx, ry = radius, ratio * radius
        refraction = rng.uniform(0.90, 1.30)
        ca, sa = math.cos(angle), math.sin(angle)
        # A conservative rectangle encloses the rotated ellipse.
        extent = math.ceil(max(rx, ry)) + 2
        x0, x1 = max(0, int(cx) - extent), min(w, int(cx) + extent + 1)
        y0, y1 = max(0, int(cy) - extent), min(h, int(cy) + extent + 1)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        u = ((xs - cx) * ca + (ys - cy) * sa) / rx
        v = (-(xs - cx) * sa + (ys - cy) * ca) / ry
        r = np.sqrt(u*u + v*v)
        # Radius gradient of a dome away from its singular outer rim.
        inv_height = 1 / np.sqrt(np.maximum(0.12, 1 - np.minimum(r, 1)**2))
        du = -refraction * rx * u * inv_height
        dv = -refraction * radius * v * inv_height
        dx, dy = du * ca - dv * sa, du * sa + dv * ca
        edge = np.clip((1 - r) * min(rx, ry) / 1.7, 0, 1)
        weight = edge**2 * (3 - 2*edge)
        displacement = weight * np.hypot(dx, dy)
        support = (weight >= 0.05) | (displacement >= 0.5)
        box = np.s_[y0:y1, x0:x1]
        if not support.any() or (mask[box] & support).any():
            continue
        # Linear interpolation of measured RGB; only the drop footprint receives
        # surface shading. Never use the other camera or a clean reference patch.
        warped = _sample(rgb, xs + dx, ys + dy)
        rim = np.exp(-((r - 0.88) / 0.095)**2)
        glint = np.exp(-((u + 0.39) / 0.23)**2 - ((v + 0.60) / 0.15)**2)
        shaded = warped * (1 - 0.19*rim[..., None])
        shaded += (255 - shaded) * (0.47 * glint[..., None])
        mixed = rgb[box] * (1 - weight[..., None]) + shaded * weight[..., None]
        dirty[box][support] = np.rint(mixed[support]).clip(0, 255).astype(np.uint8)
        mask[box] |= support
        covered += int(support[:max(0, roi_h-y0), :max(0, roi_w-x0)].sum())
        if diagnostics is not None:
            diagnostics["strength"][box][support] = weight[support]
            diagnostics["displacement_px"][box][support] = displacement[support]
        shapes.append([float(n) for n in (cx, cy, rx, ry, angle, refraction)])
    if abs(covered / area - fraction) > 0.01:
        raise RuntimeError("could not synthesize the planned 10% covered area")
    info = {
        "renderer": "photograph_cap_gradient_v1", "material": "water", "seed_key": identifier,
        "seed": seed, "rng": "PCG64", "roi_wh": [roi_w, roi_h], "target_coverage": fraction,
        "coverage": covered / area, "mask_pixels_roi": covered, "drop_count": len(shapes),
        "placement_trials": attempt - (1 if covered >= target - 0.0007 * area else 0),
        "shape_columns": ["cx", "cy", "radius_x", "radius_y", "angle_rad", "refraction"],
        "shapes": shapes, "mask_rule": "blend strength >= 0.05 or strength-weighted source shift >= 0.5 px",
    }
    return dirty, mask, info
