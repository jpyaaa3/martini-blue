"""Run shared SPS geometry once per pair, then the three original nonlearned heads."""
import argparse
import subprocess
import time
from pathlib import Path

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__ == "__main__":
    limit_cpu()
    wait_for_headroom(5.0, 180)

import cv2
import numpy as np
from sunny_binocular import select_donor
from stereo_fusion import DEFAULTS, align_sps, fuse
from sunny_matrix_io import (ROOT, cases, cell_dir, checked_png, log_dir, read_json,
                             right_cases, selected, sha, write_json, write_png)


def half_blend(left, aligned, valid):
    return np.where(valid[..., None], cv2.addWeighted(left, 0.5, aligned, 0.5, 0), left)


def methods(left, aligned, valid, options):
    start = time.perf_counter()
    half = half_blend(left, aligned, valid)
    yield "half", half, time.perf_counter() - start, None
    start = time.perf_counter()
    yam, eye = select_donor(left, aligned, valid, valid, options)
    yield "yam", yam, time.perf_counter() - start, ("eye.png", eye)
    start = time.perf_counter()
    fusion, alpha = fuse(left, aligned, valid)
    duration = time.perf_counter() - start
    yield "fusion", fusion, duration, ("alpha.png", np.rint(alpha * 65535).astype(np.uint16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    binary = ROOT / "artifacts/upstream/sps-2702e4d4/spsbin"
    if sha(binary) != cfg["sources"]["sps"] or DEFAULTS["right_down_px"] != cfg["right_down_px"]:
        raise ValueError("SPS or the vertical correction differs from the frozen configuration")
    options = read_json(ROOT / "configs/sunny_surface_v1.json")
    cv2.setNumThreads(1)
    sources = {p: sha(ROOT / p) for p in (
        "tools/run_sunny_matrix_stereo.py", "tools/stereo_fusion.py", "tools/sunny_binocular.py",
        "tools/sps_memory_guard.sh", "tools/sunny_quiet.py", "configs/sunny_fusion_v1.json", "configs/sunny_surface_v1.json")}
    config_sha = sha(args.config)
    index = []
    for split, fid, _ in selected(cfg):
        clear_dir = cell_dir(cfg, "mono", split, fid, "clean")
        clear_record = read_json(clear_dir / "mono.json")
        clear_right = checked_png(clear_dir / "right.png", clear_record["files"]["right.png"])
        for condition in cases(cfg):
            src = cell_dir(cfg, "mono", split, fid, condition)
            source = read_json(src / "mono.json")
            if source["config_sha256"] != config_sha:
                raise ValueError("Inputs belong to another configuration")
            left = checked_png(src / "input.png", source["files"]["input.png"])
            wet_right = checked_png(src / "right.png", source["files"]["right.png"])
            for right in right_cases(condition):
                donor = wet_right if right == "dirty" else clear_right
                right_sha = (source if right == "dirty" else clear_record)["files"]["right.png"]
                dest = cell_dir(cfg, "stereo", split, fid, condition) / right
                checkpoint = dest / "stereo.json"
                if checkpoint.is_file():
                    rec = read_json(checkpoint)
                    if rec["sources"] != sources or rec["config_sha256"] != config_sha:
                        raise ValueError("Incompatible saved stereo run")
                    if (rec["left_sha256"], rec["right_sha256"]) != (source["files"]["input.png"], right_sha):
                        raise ValueError("Saved stereo run used different inputs")
                    for filename, expected in rec["files"].items():
                        if sha(dest / filename) != expected:
                            raise ValueError(f"Incomplete saved stereo output: {dest / filename}")
                    index.append(rec)
                    continue
                wait_for_headroom(5.0, 180)
                resources = {}
                status, message = "success", None
                start = time.perf_counter()
                try:
                    aligned, valid, disparity = align_sps(left, donor, binary, resources=resources, gentle=True)
                except subprocess.CalledProcessError as exc:
                    status, message = "input_fallback", str(exc)
                    aligned = np.zeros_like(left)
                    valid = np.zeros(left.shape[:2], bool)
                    disparity = np.zeros(left.shape[:2], np.float32)
                geometry_time = time.perf_counter() - start
                files = {"aligned.png":write_png(dest / "aligned.png", aligned),
                         "disp.png":write_png(dest / "disp.png", np.rint(disparity * 256).astype(np.uint16))}
                timings = {}
                for method, out, seconds, extra in methods(left, aligned, valid, options):
                    if not np.array_equal(out[~valid], left[~valid]):
                        raise AssertionError("Invalid geometry modified the left image")
                    filename = method + ".png"
                    files[filename] = write_png(dest / filename, out)
                    if extra is not None:
                        name, array = extra
                        files[name] = write_png(dest / name, array)
                    timings[method] = seconds
                rec = dict(split=split, frame=fid, condition=condition, right=right, status=status,
                           message=message, left_sha256=source["files"]["input.png"], right_sha256=right_sha,
                           geometry_seconds=geometry_time, head_seconds=timings, valid_pixels=int(valid.sum()),
                           linux_nice=19, linux_cpus=1, linux_target_duty=0.25,
                           sources=sources, config_sha256=config_sha, files=files, **resources)
                write_json(checkpoint, rec)
                index.append(rec)
                print(len(index), split, fid[-12:], condition, right, status, round(geometry_time,2), flush=True)
    write_json(log_dir(cfg, "stereo") / "index.json", dict(calls=index, opencv=cv2.__version__))


if __name__ == "__main__":
    main()
