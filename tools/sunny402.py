"""Run the frozen Sunny five-method comparison on the full test manifest."""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sunny_matrix_io import DATA, ROOT, checked_png, read_json, sha, write_json
from score_restoration_pair import error_sums

CFG = read_json(ROOT / "configs/sunny_water_matrix_v1.json")
OUT = ROOT / "logs/runs/sunny-main402-v1"
STAGE = ROOT / "artifacts/runs/sunny-main402-v1"
WEIGHTS = ROOT / "author/weights/gen.pkl"


def frames():
    with (ROOT / "sunny402-manifest.csv").open(encoding="utf-8-sig") as source:
        rows = [r for r in csv.DictReader(source) if r["split"] == "test"]
    assert len(set(r["frame_id"] for r in rows)) == len(rows) == 402
    return rows


def cpu(row):
    import cv2
    from deraindrop import generate
    from stereo_fusion import align_sps
    from sunny_final_eval import BIN, head
    cv2.setNumThreads(1)
    fid = row["frame_id"]
    raw, other = [checked_png(DATA / eye / (fid + ".png"), row[eye + "_sha256"])
                  for eye in ("left", "right")]
    clean = raw[:CFG["height"], :CFG["width"]]
    for cond in CFG["conditions"]:
        name = fid + "." + cond
        record = OUT / "cpu" / (name + ".json")
        stage = STAGE / (name + ".npz")
        if record.exists() and (stage.exists() or (OUT / "gpu" / record.name).exists()):
            continue
        cfg = read_json(ROOT / "deraindrop" / (cond + ".json"))
        left, wet, _, _ = generate.generate(raw, cfg, fid, "L", CFG["replicate"])
        right, _, _, _ = generate.generate(other, cfg, fid, "R", CFG["replicate"])
        assert np.array_equal(left[~wet], clean[~wet])
        aligned, valid, _ = align_sps(left, right, BIN)
        sums = {"input": error_sums(clean, left, wet)}
        for method in ("half", "yam", "fusion"):
            sums[method] = error_sums(clean, head(method, left, aligned, valid), wet)
        temp = stage.with_suffix(".tmp.npz")
        np.savez(temp, left=left, wet=wet)
        temp.replace(stage)
        write_json(record, dict(frame=fid, condition=cond, wet=int(wet.sum()), sums=sums))
    return fid


def gpu():
    import torch
    from deraindrop.predict import load_model, restore_rgb
    torch.set_num_threads(1)
    model = load_model(WEIGHTS, device="cuda")
    done = {p.name for p in (OUT / "gpu").glob("*.json")}
    while len(done) < 3216:
        pending = [p for p in sorted((OUT / "cpu").glob("*.json")) if p.name not in done]
        if not pending:
            time.sleep(4)
        for path in pending:
            item = read_json(path)
            with Image.open(DATA / "left" / (item["frame"] + ".png")) as im:
                clean = np.asarray(im.crop((0, 0, CFG["width"], CFG["height"])))
            stage = STAGE / (path.stem + ".npz")
            with np.load(stage) as arrays:
                left, wet = arrays["left"], arrays["wet"]
            assert list(error_sums(clean, left, wet)) == item["sums"]["input"]
            result = error_sums(clean, restore_rgb(model, left), wet)
            write_json(OUT / "gpu" / path.name, result)
            done.add(path.name)
            stage.unlink()


def report():
    counts = {}
    cells = []
    for row in frames():
        for cond in CFG["conditions"]:
            name = row["frame_id"] + "." + cond + ".json"
            item = read_json(OUT / "cpu" / name)
            s = item["sums"]
            s["gan"] = read_json(OUT / "gpu" / name)
            cells.append(item)
            for region, measure in (("whole", sum), ("wet", lambda v: v[0])):
                for other in ("input", "gan"):
                    diff = measure(s["fusion"]) - measure(s[other])
                    for group in ("all", cond):
                        key = "/".join((group, region, other))
                        counts.setdefault(key, [0, 0, 0])[(diff > 0) - (diff < 0) + 1] += 1
    write_json(OUT / "results.json", dict(counts_WTL=counts, cells=cells))
    print({k:v for k,v in counts.items() if k.startswith("all/")})


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        from sunny_final_eval import BIN
        assert sha(BIN) == CFG["sources"]["sps"]
        assert sha(ROOT / "deraindrop/generate.py") == CFG["renderer_sha256"]
        STAGE.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
            for fid in pool.map(cpu, frames()):
                print(fid, flush=True)
    elif sys.argv[1] == "gpu":
        assert sha(WEIGHTS) == CFG["sources"]["gan_weights"]
        gpu()
    else:
        report()
