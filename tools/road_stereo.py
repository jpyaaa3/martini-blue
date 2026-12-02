"""Independent protective-window baseline on rectified DrivingStereo RGB.

Only the pair, glass geometry, and fixed matching thresholds enter restore_road.
The optional known-mask diagnostic must be called separately.
"""
import numpy as np

from yamashita_match import _gray, _trust, _two_way_ncc


def _row_background(disparity, reliable):
    """Interpolate each row using its own anchors; an anchorless row stays unknown."""
    h, w = disparity.shape
    x = np.arange(w)
    result = np.full((h, w), np.nan, dtype=np.float32)
    for y in range(h):
        anchors = np.flatnonzero(reliable[y])
        if anchors.size:
            result[y] = np.interp(x, anchors, disparity[y, anchors])
    return result


def _warp(right, disparity):
    """Sample right RGB at x_L - d via linear interpolation, without edge wrapping."""
    h, w = disparity.shape
    x = np.arange(w, dtype=np.float32)[None, :] - disparity
    valid = np.isfinite(x) & (x >= 0) & (x <= w - 1)
    lo = np.floor(np.where(valid, x, 0)).astype(np.int32)
    hi = np.minimum(lo + 1, w - 1)
    t = np.where(valid, x - lo, 0).astype(np.float32)[..., None]
    y = np.arange(h)[:, None]
    values = (1 - t) * right[y, lo] + t * right[y, hi]
    return x, valid, values


def _residual_median(left, warped, valid):
    # Only complete 5x5 windows with 25 valid donors can trigger a detection.
    residual = np.abs(_gray(left) - _gray(warped)) * 255.0
    residual = np.where(valid, residual, np.nan).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(residual, (5, 5))
    median = np.full(residual.shape, np.nan, dtype=np.float32)
    for start in range(0, windows.shape[0], 32):
        block = windows[start:start + 32]
        median[start+2:start+2+len(block), 2:-2] = np.median(block, axis=(-2, -1))
    return median


def _copy_left(left, warped, donor_x, valid, detected):
    replaced = detected & valid
    output = left.copy()
    output[replaced] = np.rint(warped[replaced]).clip(0, 255).astype(np.uint8)
    return {"output": output, "detected": detected, "replaced": replaced,
            "donor_x": np.where(replaced, donor_x, np.nan).astype(np.float32)}


def restore_road(left, right, *, max_disparity=256, residual_threshold=20,
                 glass_disparity=None, window=11, min_ncc=0.4, roundtrip_px=4,
                 glass_tolerance=10.0):
    """Apply fixed pilot criteria; positive disparities have sign xL-xR.

    d_left is the raw integer NCC winner, -1 at unmatchable pixels. d_background
    is the row-wise estimate used for warping, unknown on anchorless rows. Only
    replaced pixels have finite donor_x. paper_detected is the original glass
    gate applied to the same NCC results, when glass disparity has been supplied.
    """
    if (left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3
            or left.dtype != np.uint8 or right.dtype != np.uint8):
        raise ValueError("Expected an equal-sized rectified uint8 RGB pair")
    if (window < 3 or window % 2 == 0 or min(left.shape[:2]) < max(5, window)
            or max_disparity < 0):
        raise ValueError("Invalid matching window or search range")
    (dl, dr), (sl, _) = _two_way_ncc(_gray(left), _gray(right), window, max_disparity)
    trusted = _trust(dl, dr, sl, -1, min_ncc, roundtrip_px)
    background = _row_background(dl, trusted)
    x, valid, warped = _warp(right, background)
    median = _residual_median(left, warped, valid)
    detected = (~trusted) & valid & (median > residual_threshold)
    result = _copy_left(left, warped, x, valid, detected)
    result.update(d_left=dl, trusted_left=trusted, score_left=sl, d_background=background,
                  residual_median=median)
    if glass_disparity is not None:
        result["paper_detected"] = trusted & (np.abs(dl - glass_disparity) < glass_tolerance)
    return result


def restore_known_mask(left, right, mask, match_result):
    """Diagnostic only: inject the known stain mask; all disparity anchors still come from the dirty pair."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != left.shape[:2]:
        raise ValueError("Mask size differs from the reference image")
    background = _row_background(match_result["d_left"], match_result["trusted_left"] & ~mask)
    x, valid, warped = _warp(right, background)
    result = _copy_left(left, warped, x, valid, mask)
    result["d_background"] = background
    return result
