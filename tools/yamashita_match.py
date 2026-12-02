"""Tanaka/Yamashita rectified-stereo detection and right-to-left restoration."""

import numpy as np


def _gray(rgb):
    # BT.601 luma from RGB (not BGR), normalized to improve scale independence.
    return (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114) / 255.0


def _box_sum(image, w):
    """Sums of all fully supported w-by-w windows, indexed by top-left corner."""
    integral = np.pad(image.cumsum(0, dtype=np.float64).cumsum(1), ((1, 0), (1, 0)))
    return integral[w:, w:] - integral[:-w, w:] - integral[w:, :-w] + integral[:-w, :-w]


def _two_way_ncc(left, right, window, max_disparity):
    # For each d, the correlation at xL and xR=xL-d is the same; its two
    # independent argmax updates yield the forward and reverse correspondences.
    h, width = left.shape
    area = window ** 2
    radius = window // 2
    n = width - window + 1
    lsum, rsum = _box_sum(left, window), _box_sum(right, window)
    lss = np.maximum(_box_sum(left * left, window) - lsum ** 2 / area, 0.0)
    rss = np.maximum(_box_sum(right * right, window) - rsum ** 2 / area, 0.0)
    scores = [np.full((h, width), -np.inf) for _ in range(2)]
    disparities = [np.full((h, width), -1, dtype=np.int16) for _ in range(2)]
    rows = slice(radius, h - radius)
    for d in range(min(max_disparity, n - 1) + 1):
        lcols, rcols = slice(d, n), slice(0, n - d)
        covariance = (_box_sum(left[:, d:] * right[:, :width - d], window)
                      - lsum[:, lcols] * rsum[:, rcols] / area)
        denominator = np.sqrt(lss[:, lcols] * rss[:, rcols])
        valid = (lss[:, lcols] > 1.e-9) & (rss[:, rcols] > 1.e-9)
        ncc = np.full(covariance.shape, -np.inf)
        np.divide(covariance, denominator, where=valid, out=ncc)
        np.clip(ncc, -1.0, 1.0, out=ncc, where=valid)
        for i, pixels in enumerate((slice(radius+d, width-radius),
                                    slice(radius, width-radius-d))):
            best = scores[i][rows, pixels]
            better = ncc > best  # equal-score ties retain the smaller disparity
            disparities[i][rows, pixels][better] = d
            np.copyto(best, ncc, where=better)
    return disparities, scores


def _trust(forward, reverse, score, direction, min_ncc, roundtrip_px):
    x = np.arange(forward.shape[1])[None, :]
    offset = x + direction * forward
    in_bounds = (offset >= 0) & (offset < forward.shape[1])
    back = np.take_along_axis(reverse, np.clip(offset, 0, forward.shape[1] - 1), axis=1)
    return ((forward >= 0) & in_bounds & (back >= 0) & (score >= min_ncc)
            & (np.abs(forward - back) <= roundtrip_px))


def _seed_disparity(d, known):
    """Initialize missing values from measured non-glass disparities only."""
    h, w = d.shape
    field = np.full((h, w), np.nan, dtype=np.float64)
    ys = np.flatnonzero(known.any(axis=1))
    if not ys.size:
        return field
    x = np.arange(w)
    for y in ys:
        xs = x[known[y]]
        field[y] = np.interp(x, xs, d[y, xs])
    for y in np.flatnonzero(~known.any(axis=1)):
        field[y] = field[ys[np.abs(ys - y).argmin()]]
    return field


def _curvature(u):
    """Curvature times gradient magnitude using centered differences, Eq. (3)."""
    p = np.pad(u, 1, mode="edge")
    l, r, t, b = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
    gx, gy = (r-l)*0.5, (b-t)*0.5
    mixed = (p[2:, 2:] - p[:-2, 2:] - p[2:, :-2] + p[:-2, :-2])*0.25
    norm_sq = gx*gx + gy*gy
    return ((r+l-2*u)*gy*gy - 2*gx*gy*mixed + (b+t-2*u)*gx*gx) / (norm_sq + 1.e-12)


def _transport(u):
    """Isophote transport of Laplacian with the upwind gradient, Eqs. (5–10)."""
    p = np.pad(u, 1, mode="edge")
    l, r, t, b = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
    gx, gy = (r-l)*0.5, (b-t)*0.5
    lap = np.pad(r+l+t+b-4*u, 1, mode="edge")
    dx_lap = lap[1:-1, 2:] - lap[1:-1, :-2]
    dy_lap = lap[2:, 1:-1] - lap[:-2, 1:-1]
    beta = (-gy*dx_lap + gx*dy_lap) / np.sqrt(gx*gx + gy*gy + 1.e-12)
    norm_sq = np.zeros_like(u)
    for backward, forward in ((u-l, r-u), (u-t, b-u)):
        norm_sq += np.where(beta > 0, np.minimum(backward, 0)**2 + np.maximum(forward, 0)**2,
                            np.maximum(backward, 0)**2 + np.minimum(forward, 0)**2)
    return beta * np.sqrt(norm_sq)


def _components(mask):
    """Yield the coordinates of each 8-connected component of the estimated mask."""
    remaining = mask.copy()
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if not remaining[y, x]:
            continue
        stack = [(int(y), int(x))]
        remaining[y, x] = False
        points = []
        while stack:
            y0, x0 = stack.pop()
            points.append((y0, x0))
            for row in range(max(0, y0-1), min(h, y0+2)):
                for col in range(max(0, x0-1), min(w, x0+2)):
                    if remaining[row, col]:
                        remaining[row, col] = False
                        stack.append((row, col))
        yield np.asarray(points, dtype=np.intp).T


def _square_dilation(mask, radius):
    a = np.pad(mask.astype(np.int32), radius)
    sums = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    n = 2 * radius + 1
    return (sums[n:, n:] - sums[:-n, n:] - sums[n:, :-n] + sums[:-n, :-n]) > 0


def ring_median_seed(field, disparity, known, detected, window):
    """Seed each component from a surrounding trusted 2D ring.

    Samples in the NCC half-window halo around any detection are excluded.
    The outer radius is one further NCC window. An empty ring retains the
    scanline initialization. All arguments derive from the noisy stereo pair.
    """
    r = window // 2
    outer = r + window
    valid = known & ~_square_dilation(detected, r)
    for rows, cols in _components(detected):
        y0, x0 = max(0, int(rows.min())-outer), max(0, int(cols.min())-outer)
        sub = np.s_[y0:rows.max()+outer+1, x0:cols.max()+outer+1]
        component = np.zeros_like(detected[sub])
        component[rows-y0, cols-x0] = True
        ring = _square_dilation(component, outer) & valid[sub]
        samples = disparity[sub][ring]
        if samples.size:
            field[rows, cols] = np.median(samples)


def _background(d, trusted, detected, window=11, seed_mode="scanline"):
    """Disparity inpainting, adapted from Bertalmío et al., SIGGRAPH 2000.

    Initialize missing/unreliable disparities by scanline interpolation. Hold the
    exterior fixed to preserve stereo observations. Normalize observed disparity
    range, alternate 8 isophote transport + 2 curvature steps per cycle,
    stopping at cycle change < 1e-5 or 40 cycles. A 3px halo supplies boundary
    derivatives. No image-intensity or ground-truth samples enter this solver.
    """
    known = trusted & ~detected
    result = np.where(known, d, np.nan).astype(np.float32)
    if not known.any() or not detected.any():
        return result
    y, x = np.nonzero(detected)
    roi = np.s_[max(0,y.min()-3):y.max()+4, max(0,x.min()-3):x.max()+4]
    initial = _seed_disparity(d, known)
    if seed_mode == "component_ring_median":
        ring_median_seed(initial, d, known, detected, window)
    init = initial[roi]
    mask = detected[roi]
    lo, hi = init.min(), init.max()
    if hi > lo:
        u = (init-lo) / (hi-lo)
        for _ in range(40):
            previous = u[mask].copy()
            for operation in [_transport]*8 + [_curvature]*2:
                change = operation(u)
                u[mask] = np.clip(u[mask] + 0.08 * change[mask], 0.0, 1.0)
            if np.max(np.abs(u[mask] - previous)) < 1.e-5:
                break
        init = lo + (hi-lo) * u
    result[roi][mask] = init[mask]
    return result


def restore_left(left_rgb, right_rgb, glass_disparity, *, max_disparity=96,
                 window=11, min_ncc=0.4, roundtrip_px=4, glass_tolerance=10.0,
                 seed_mode="scanline"):
    """Restore the left image from two rectified uint8 RGB images and glass disparity.

    Disparities in both views use positive xL−xR. Border/textureless pixels
    without any valid match have disparity -1 and score -inf. d_background
    includes known non-glass and reconstructed glass pixels, others NaN.
    donor_x is NaN except where a right-view sample was actually copied.
    """
    if seed_mode not in ("scanline", "component_ring_median"):
        raise ValueError("Unknown disparity seed mode")
    left, right = np.asarray(left_rgb), np.asarray(right_rgb)
    if (left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3
            or left.dtype != np.uint8 or right.dtype != np.uint8):
        raise ValueError("Expected a same-sized rectified pair of uint8 RGB images")
    h, w = left.shape[:2]
    if window < 3 or window % 2 == 0 or window > min(h, w) or max_disparity < 0:
        raise ValueError("Invalid NCC window or disparity search range")
    (dl, dr), (sl, sr) = _two_way_ncc(_gray(left), _gray(right), window, max_disparity)
    tl = _trust(dl, dr, sl, -1, min_ncc, roundtrip_px)
    tr = _trust(dr, dl, sr, +1, min_ncc, roundtrip_px)
    al, ar = tl & (abs(dl - glass_disparity) < glass_tolerance), tr & (abs(dr - glass_disparity) < glass_tolerance)
    bg = _background(dl, tl, al, window, seed_mode)
    xpos = np.arange(w)[None, :] - bg
    replaced = al & np.isfinite(xpos) & (xpos >= 0) & (xpos <= w - 1)
    y, x = np.nonzero(replaced)
    xp = xpos[y, x]
    x0 = np.floor(xp).astype(np.intp)
    x1 = np.minimum(x0 + 1, w-1)
    frac = (xp - x0)[:, None]
    result = left.copy()
    result[y, x] = np.rint((1-frac)*right[y, x0] + frac*right[y, x1]).astype(np.uint8)
    return dict(output=result, d_left=dl, d_right=dr, score_left=sl, score_right=sr,
                trusted_left=tl, trusted_right=tr, detected_left=al, detected_right=ar,
                d_background=bg, donor_x=np.where(replaced, xpos, np.nan).astype(np.float32),
                replaced=replaced)
