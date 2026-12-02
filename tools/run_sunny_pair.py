"""Measure the first fixed Sunny pilot pair using the downloaded real observations."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

from road_drops import contaminate
from road_plot import render_road_figure
from road_stereo import restore_known_mask, restore_road
from sunny_manifest import CALIBRATION_HASH, SEQUENCE, sha256


ROOT = Path(__file__).resolve().parents[1]


def read_png(path, expected_sha, rgb=False):
    if sha256(path) != expected_sha:
        raise ValueError(f"Image differs from frozen manifest: {path.name}")
    with Image.open(path) as image:
        if rgb and image.mode != "RGB":
            raise ValueError(f"Expected RGB at {path}")
        return np.array(image)


def projection_scale(path):
    if sha256(path) != CALIBRATION_HASH:
        raise ValueError("Calibration does not match this drive")
    fields = {}
    for line in path.read_text().splitlines():
        name, _, values = line.partition(":")
        if name in ("P_rect_101", "P_rect_103"):
            fields[name] = np.asarray(values.split(), dtype=float).reshape(3, 4)
    return float(fields["P_rect_101"][0, 3] - fields["P_rect_103"][0, 3])


def smooth_valid(a, weights):
    # Separable Gaussian convolution on complete windows. No border padding.
    def along(values, axis):
        length = values.shape[axis] - len(weights) + 1
        target_shape = list(values.shape)
        target_shape[axis] = length
        result = np.zeros(target_shape, dtype=np.float64)
        for i, weight in enumerate(weights):
            sl = [slice(None)] * values.ndim
            sl[axis] = slice(i, i + length)
            result += weight * values[tuple(sl)]
        return result
    return along(along(a, 1), 0)


def ssim(pred, clean):
    weights = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    weights /= weights.sum()
    values = []
    for channel in range(3):
        a, b = pred[..., channel], clean[..., channel]
        ma, mb = smooth_valid(a, weights), smooth_valid(b, weights)
        va, vb = smooth_valid(a*a, weights)-ma*ma, smooth_valid(b*b, weights)-mb*mb
        cov = smooth_valid(a*b, weights)-ma*mb
        values.append(np.mean(((2*ma*mb + 0.01**2) * (2*cov + 0.03**2))
                              / ((ma*ma + mb*mb + 0.01**2) * (va + vb + 0.03**2))))
    return float(np.mean(values))


def evaluate(output, ref, mask, swapped, detected, donors, gt, roi):
    a, b = output[roi].astype(float)/255, ref[roi].astype(float)/255
    m, used, pred, gt = mask[roi], swapped[roi], detected[roi], gt[roi]
    error = np.abs(a-b).mean(axis=2)
    mse = float(np.mean((a-b)**2))
    tp = int(np.count_nonzero(pred & m))
    eligible = m & (gt > 0)
    checked = eligible & used
    diff = np.abs(np.arange(m.shape[1])[None, :] - donors[roi] - gt)[checked] if donors is not None else np.array([])
    return {
        "masked_mae_0_255": float(error[m].mean()*255), "outside_mae_0_255": float(error[~m].mean()*255),
        "full_mae_0_255": float(error.mean()*255), "full_psnr_db": -10*math.log10(mse) if mse else "inf",
        "full_ssim": ssim(a, b), "detected_px": int(pred.sum()), "copied_px": int(used.sum()),
        "copied_inside_px": int((used & m).sum()), "copied_outside_px": int((used & ~m).sum()),
        "mask_iou": tp / int(np.count_nonzero(pred | m)), "sparse_gt_inside_px": int(eligible.sum()),
        "sparse_gt_inside_and_copied_px": len(diff), "epe_on_these_px": float(diff.mean()) if diff.size else None,
        "within_1px_on_these_px": int((diff<=1).sum())
    }


def verify_donor_copy(result, right):
    ys, xs = np.nonzero(result["replaced"])
    if not len(xs):
        return 0
    donor = result["donor_x"][ys,xs]
    low = np.floor(donor).astype(int)
    high = np.minimum(low + 1, right.shape[1]-1)
    fraction = (donor - low).astype(np.float32)[:,None]
    rgb = np.rint((1-fraction)*right[ys,low] + fraction*right[ys,high]).clip(0,255).astype(np.uint8)
    if not np.array_equal(rgb, result["output"][ys,xs]):
        raise ValueError("Output pixels disagree with the measured right-camera lookup")
    return len(xs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/DrivingStereo/Sunny")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "console.log" for p in out.iterdir()):
        parser.error("choose a new output directory")
    with (ROOT/"manifests/sunny-v1.csv").open(encoding="ascii", newline="") as f:
        row = next(row for row in csv.DictReader(f) if row["split"]=="dev" and row["pilot"]=="1")
    frame = row["frame_id"]
    if frame != cfg["frame_id"]:
        raise ValueError("Configured first pilot frame differs from the frozen split")
    def path(side):
        return args.data / side / (frame+".png")
    left = read_png(path("left"), row["left_sha256"], rgb=True)
    right = read_png(path("right"), row["right_sha256"], rgb=True)
    if left.shape != (800,1758,3) or right.shape != left.shape:
        raise ValueError("Unexpected camera image dimensions")
    fb = projection_scale(args.data / "calibration" / (SEQUENCE+".txt"))
    drop_maps = {}
    dirty, mask, drop_info = contaminate(left, frame, diagnostics=drop_maps)
    glass = fb / cfg["glass_distance_m"]
    start = time.perf_counter()
    blind = restore_road(dirty, right, glass_disparity=glass, **cfg["stereo"])
    runtime = time.perf_counter() - start
    if blind["paper_detected"].any():
        raise ValueError("Near-glass gate unexpectedly detected a cross-view match")
    diag = restore_known_mask(dirty, right, mask, blind)
    disparity = read_png(path("disparity"), row["disparity_sha256"]).astype(np.float32)/128
    w, h = cfg["roi_wh"]
    roi = np.s_[:h, :w]
    zero = np.zeros_like(mask)
    stats = {"input": evaluate(dirty, left, mask, zero, zero, None, disparity, roi)}
    stats["paper_21cm"] = dict(stats["input"])
    for name, result in [("auto", blind), ("known_mask", diag)]:
        stats[name] = evaluate(result["output"], left, mask, result["replaced"], result["detected"],
                               result["donor_x"], disparity, roi)
        stats[name]["verified_right_samples_full_frame"] = verify_donor_copy(result, right)
    # First view is an original photograph. Record its file identity and enforce unchanged background.
    if np.any(dirty[~mask] != left[~mask]):
        raise ValueError("Corruption altered pixels outside its mask")
    figure = render_road_figure(out/"figure.png", left=left, right=right, dirty=dirty, restored=blind["output"],
                                mask=mask, frame_id=frame, oracle=diag["output"], disparity=disparity,
                                native_detected=int(blind["paper_detected"].sum()))
    for name, data in {"dirty_left": dirty, "auto": blind["output"], "known_mask": diag["output"],
                       "mask": mask, "auto_detected": blind["detected"]}.items():
        Image.fromarray(data.astype(np.uint8)*255 if data.dtype == np.bool_ else data).save(out/(name+".png"))
    np.savez_compressed(out/"donors.npz", auto=blind["donor_x"], known_mask=diag["donor_x"])
    np.savez_compressed(out/"drop_maps.npz", **drop_maps)
    info = {
        "frame": frame, "source": "DrivingStereo Sunny, real rectified left and right, full-size",
        "source_sha256": {k: row[k+"_sha256"] for k in ("left","right","disparity")},
        "calibration_sha256": CALIBRATION_HASH, "fB_px_m": fb, "assumed_glass_disparity_px": glass,
        "shape_wh": [left.shape[1],left.shape[0]], "roi_wh": [w,h], "true_mask_area_px": int(mask[roi].sum()),
        "coverage_in_roi": float(mask[roi].mean()), "auto_stereo_runtime_s": round(runtime,3),
        "seed_and_renderer": drop_info, "metrics": stats, "figure": figure,
        "versions": {"numpy":np.__version__, "pillow":PIL.__version__},
        "output_sha256": {p.name:sha256(p) for p in sorted(out.iterdir()) if p.name != "console.log"}
    }
    (out/"metrics.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(frame, "full size", left.shape, "mask fraction", info["coverage_in_roi"], flush=True)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
