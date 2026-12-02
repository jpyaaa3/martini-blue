"""Generate, restore, and score the preregistered two-plane stereo control."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

from yamashita_figure import render_figure
from yamashita_match import restore_left
from yamashita_scene import make_scene


def window_interior(mask, window):
    """Pixels whose complete NCC window lies in the given ground-truth region."""
    radius = window // 2
    padded = np.pad(mask.astype(np.int32), radius)
    sums = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    totals = sums[window:, window:] - sums[:-window, window:] - sums[window:, :-window] + sums[:-window, :-window]
    return totals == window * window


def donor_clear(right_clear, shift):
    rows, cols = np.indices(right_clear.shape)
    xs = cols - shift
    low = np.floor(xs).astype(int)
    high = np.ceil(xs).astype(int)
    return ((low >= 0) & (high < right_clear.shape[1])
            & right_clear[rows, low.clip(0, right_clear.shape[1] - 1)]
            & right_clear[rows, high.clip(0, right_clear.shape[1] - 1)])


def masked_mean(array, mask):
    return float(np.mean(array[mask])) if mask.any() else None


def matching_summary(estimate, trusted, interior, expected):
    valid = trusted & interior
    values = estimate[valid]
    return {
        "interior_pixels": int(interior.sum()), "trusted_pixels": len(values),
        "median_disparity_px": float(np.median(values)) if len(values) else None,
        "median_absolute_error_px": float(np.median(np.abs(values - expected))) if len(values) else None,
    }


def score(scene, result, control, config, glass, background):
    clean, left = scene["clean_left"], scene["left"]
    truth, right_truth = scene["mask_left"], scene["mask_right"]
    detected = result["detected_left"]
    trusted, disparity = result["trusted_left"], result["d_left"]
    visible = donor_clear(~right_truth, background)
    window = config["match"]["window"]
    bg_interior = window_interior(~truth, window) & donor_clear(window_interior(~right_truth, window), background)
    glass_interior = window_interior(truth, window) & donor_clear(window_interior(right_truth, window), glass)
    before = np.abs(left.astype(np.int16) - clean).mean(axis=2)
    after = np.abs(result["output"].astype(np.int16) - clean).mean(axis=2)
    errors = {}
    for name, mask in {"all": np.ones_like(truth), "true_stain": truth,
                       "outside_stain": ~truth, "stain_donor_visible": truth & visible,
                       "stain_donor_hidden_or_outside": truth & ~visible}.items():
        errors[name] = {"pixels": int(mask.sum()), "before_mae_0_255": masked_mean(before, mask),
                        "after_mae_0_255": masked_mean(after, mask)}
    x, y = config["probe_xy"]
    applied = bool(result["replaced"][y, x])
    probe = {
        "left_xy": [x, y], "true_right_background_xy": [x - background, y],
        "true_right_glass_xy": [x - glass, y], "left_occluded": bool(truth[y, x]),
        "true_donor_visible": bool(visible[y, x]), "detected": bool(detected[y, x]),
        "raw_ncc_disparity_px": int(disparity[y, x]),
        "raw_ncc": float(result["score_left"][y, x]) if np.isfinite(result["score_left"][y, x]) else None,
        "background_disparity_px": float(result["d_background"][y, x]) if applied else None,
        "selected_right_x": float(result["donor_x"][y, x]) if applied else None,
        "left_rgb": left[y, x].tolist(), "restored_rgb": result["output"][y, x].tolist(),
        "reference_rgb": clean[y, x].tolist(),
    }
    bg = matching_summary(disparity, trusted, bg_interior, background)
    glass_match = matching_summary(disparity, trusted, glass_interior, glass)
    overlap, union = int((detected & truth).sum()), int((detected | truth).sum())
    vis = errors["stain_donor_visible"]
    return {
        "method": "Tanaka-Yamashita 2006, discrete reproduction on a two-plane synthetic control",
        "geometry": {"true_background_disparity_px": background, "expected_glass_disparity_px": glass},
        "frame_size_wh": [left.shape[1], left.shape[0]], "roi": "entire left image",
        "matching": {"background": bg, "glass": glass_match},
        "detection": {"true_positive": overlap, "false_positive": int((detected & ~truth).sum()),
                      "false_negative": int((~detected & truth).sum()), "iou": overlap / union},
        "replaced_pixels": int(result["replaced"].sum()), "regions": errors, "probe": probe,
        "clean_control": {"detected_pixels": int(control["detected_left"].sum()),
                          "changed_pixels": int(np.any(control["output"] != clean, axis=2).sum())},
        "checks": {
            "trusted_background_median_error_at_most_one_px": bg["median_absolute_error_px"] is not None and bg["median_absolute_error_px"] <= 1,
            "glass_and_background_separated": glass_match["median_absolute_error_px"] is not None and glass_match["median_absolute_error_px"] <= 1
                                              and bg["median_absolute_error_px"] is not None and bg["median_absolute_error_px"] <= 1,
            "visible_stain_mae_improved": bool(vis["pixels"] and vis["after_mae_0_255"] < vis["before_mae_0_255"]),
            "probe_found_correct_donor_within_one_px": bool(applied and visible[y, x] and abs(probe["selected_right_x"] - (x - background)) <= 1),
        },
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "console.log" for p in out.iterdir()):
        parser.error("choose a fresh output folder or the logger's new run folder")
    scene = make_scene(cfg)
    glass = cfg["focal_px"] * cfg["baseline_m"] / cfg["glass_depth_m"]
    background = cfg["focal_px"] * cfg["baseline_m"] / cfg["background_depth_m"]
    started = time.perf_counter()
    result = restore_left(scene["left"], scene["right"], glass, **cfg["match"])
    elapsed = time.perf_counter() - started
    control = restore_left(scene["clean_left"], scene["clean_right"], glass, **cfg["match"])
    metrics = score(scene, result, control, cfg, glass, background)
    metrics["background_initialization"] = cfg["match"].get("seed_mode", "scanline")
    metrics["numpy_version"], metrics["pillow_version"] = np.__version__, PIL.__version__
    metrics["dirty_pair_elapsed_s"] = round(elapsed, 4)
    metrics["config_sha256"] = sha256(args.config)
    rasters = {name: scene[name] for name in ("left", "right", "clean_left", "clean_right", "mask_left", "mask_right")}
    rasters.update(restored=result["output"], detected=result["detected_left"], replaced=result["replaced"])
    for name, data in rasters.items():
        if data.dtype == np.bool_:
            data = data.astype(np.uint8) * 255
        Image.fromarray(data).save(out / f"{name}.png")
    np.savez_compressed(out / "correspondence.npz",
                        **{name: result[name] for name in ("d_left", "d_right", "trusted_left", "trusted_right",
                                                           "score_left", "d_background", "donor_x")})
    x, y = cfg["probe_xy"]
    selected = metrics["probe"]["selected_right_x"]
    if selected is not None:
        render_figure(out / "figure.png", left=scene["left"], right=scene["right"], clean=scene["clean_left"],
                      restored=result["output"], true_mask=scene["mask_left"], detected=result["detected_left"],
                      point=(x, y), donor=(round(selected), y), calib_glass_shift=glass,
                      bg_est=float(result["d_background"][y, x]), metrics=metrics)
    metrics["files_sha256"] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.name != "console.log"}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("matching", "detection", "regions", "probe", "clean_control", "checks")}, indent=2))


if __name__ == "__main__":
    main()
