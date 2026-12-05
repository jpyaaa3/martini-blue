"""Cross-check the new decision rules on the original frozen C07 PNGs."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from deraindrop import generate as renderer
from score_restoration_pair import read_roi, score_pair
from score_yolo_lines import lines, match, measure
from sunny_binocular import DATA, ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls():
    im = np.zeros((64, 64, 3), np.uint8)
    full = np.full_like(im, 255)
    wet = np.zeros(im.shape[:2], bool)
    r = score_pair(im, im, full, wet)
    assert r["inside_gain"] is None and r["outside_damage"] == 255 and r["net_gain"] == -255
    wet[:] = True
    r = score_pair(im, full, im, wet)
    assert r["outside_damage"] is None and r["inside_gain"] == r["net_gain"] == 255
    wet[:, :16] = False
    dirty = np.where(wet[:, :, None], full, im)
    r = score_pair(im, dirty, dirty, wet)
    assert r["net_gain"] == r["inside_gain"] == r["outside_damage"] == 0
    im[18:23, 8:57] = 255
    clean_lines = lines(im)
    absent_lines = lines(np.zeros_like(im))
    same = measure(clean_lines, clean_lines, wet)[0]
    gone = measure(clean_lines, absent_lines, wet)[0]
    empty = measure(absent_lines, absent_lines, wet)[0]
    assert 0 < same["reference"] and same["lost"] == same["broken"] == same["rim"] == 0
    assert gone["lost"] == same["reference"] and gone["broken"] == 0
    assert empty["segments"] == empty["reference"] == 0 and match([], []) == []
    return dict(erased_reference_pixels=gone["reference"], erased_internal_breaks=gone["broken"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs/EVALUATION_V2.md")
    parser.add_argument("--out", type=Path, help="New JSON file for the verified per-image measurements")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    checks = controls()
    runs = ROOT / "logs/runs"
    baseline_path = runs / "sunny-yolo-lines-dev3-v1/results.json"
    before = json.loads(baseline_path.read_text())["records"]
    pilot = runs / "sunny-c07-head-to-head-v1"
    with (ROOT / "manifests/sunny-v1.csv").open() as f:
        manifest = {row["frame_id"]: row for row in csv.DictReader(f)}
    comparisons = []
    c07 = [r for r in before if r["condition"].startswith("c07")]
    assert len(c07) == len({r["frame"] for r in c07}) == 3
    condition = c07[0]["condition"]
    assert all(r["condition"] == condition for r in c07)
    config_path = Path(renderer.__file__).parent / (condition + ".json")
    cfg = json.loads(config_path.read_text())
    for i, previous in enumerate(c07, 1):
        folder = pilot / f"{i:02}"
        fid = previous["frame"]
        clean_path = DATA / "left" / (fid + ".png")
        assert digest(clean_path) == manifest[fid]["left_sha256"]
        with Image.open(clean_path) as pic:
            original = np.asarray(pic.convert("RGB"))
        ref = read_roi(clean_path)
        a, wet, _, _ = renderer.generate(original, cfg, fid, "L", 0)
        assert np.array_equal(a, read_roi(folder / "input.png"))
        assert np.array_equal(a[~wet], ref[~wet])
        clean_lines = lines(ref)
        records = json.loads((folder / "scores.json").read_text())
        assert len(records) == 8
        for rec in records:
            key = rec["method"] if rec["right"] == "gan" else f"{rec['right']}-{rec['method']}"
            path = folder / (key + ".png")
            assert digest(path) == rec["sha256"] and digest(folder / "input.png") == rec["input_sha256"]
            out = read_roi(path)
            score = score_pair(ref, a, out, wet)
            if i == 1 and key == "dirty-fusion":
                with TemporaryDirectory() as temp_folder:
                    mask_path = Path(temp_folder) / "mask.png"
                    Image.fromarray(wet.astype(np.uint8) * 255).save(mask_path)
                    command = [sys.executable, str(ROOT / "tools/score_restoration_pair.py"),
                               "--clean", str(clean_path), "--input", str(folder / "input.png"),
                               "--output", str(path), "--mask", str(mask_path)]
                    cli = subprocess.run(command, check=True, capture_output=True, text=True)
                    assert json.loads(cli.stdout) == score
            linescore = measure(clean_lines, lines(out), wet)[0]
            assert linescore["broken"] == rec["broken"] and linescore["rim"] == rec["rim"]
            base = next(r for r in records if r["method"] == "input")
            assert np.allclose(
                [score["inside_gain"], score["outside_damage"], score["net_gain"], score["output_full_mae"]],
                [base["inside"] - rec["inside"], rec["outside"] - base["outside"],
                 base["full"] - rec["full"], rec["full"]], atol=1e-12, rtol=0)
            p = score["wet_pixels"] / wet.size
            assert np.isclose(score["net_gain"], p * score["inside_gain"] - (1-p) * score["outside_damage"],
                              atol=1e-12, rtol=0)
            comparisons.append(dict(method=key, frame=fid, fraction=p, png_sha256=rec["sha256"],
                                    input_sha256=rec["input_sha256"], yolo_kept=rec["kept"],
                                    yolo_new=len(rec["new"]), **score, **linescore))
        print("verified scene", i, flush=True)
    stats = {}
    for key in dict.fromkeys(r["method"] for r in comparisons):
        rs = [r for r in comparisons if r["method"] == key]
        stats[key] = {k: mean(r[k] for r in rs) for k in ("inside_gain","outside_damage","net_gain")}
        stats[key].update(line_retention_macro=mean(1-r["lost"]/r["reference"] for r in rs),
                          line_retention_pooled=1-sum(r["lost"] for r in rs)/sum(r["reference"] for r in rs),
                          net_wins=sum(r["net_gain"]>0 for r in rs))
    assert len(before) == len(comparisons) == 24
    summary = dict(controls=checks, unchanged_baseline_3_scenes_8_conditions={
        "clean_box_opportunities": sum(len(r["clean_boxes"]) for r in before),
        "kept": sum(len(r["matched"]) for r in before),
        "lost": sum(len(r["lost"]) for r in before),
        "new": sum(len(r["new"]) for r in before),
    }, methods=stats)
    print(json.dumps(summary, indent=2))
    if args.out:
        sources = {
            "grader": ROOT / "tools/score_restoration_pair.py",
            "line_grader": ROOT / "tools/score_yolo_lines.py",
            "verification": Path(__file__),
            "protocol": args.protocol,
            "renderer": Path(renderer.__file__),
            "condition": config_path,
            "original_c07_summary": pilot / "summary.json",
            "original_yolo_results": baseline_path,
        }
        result = dict(input_run=pilot.name, condition=condition,
                      opencv=cv2.__version__, numpy=np.__version__,
                      source_sha256={key: digest(path) for key, path in sources.items()},
                      summary=summary, records=comparisons)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
