"""Freeze paired RGB inputs, masks and the standard single-view CUDA outputs."""
import argparse
import time
from pathlib import Path

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__ == "__main__":
    limit_cpu()
    wait_for_headroom(3.0)

import cv2
import numpy as np
import torch
from deraindrop import generate as renderer
from deraindrop import model as gan_module
from deraindrop import predict
from run_sunny_pair import read_png
from sunny_matrix_io import (DATA, ROOT, cases, cell_dir, checked_png, log_dir, read_json,
                             selected, sha, write_json, write_png)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for path, required in [(Path(renderer.__file__), cfg["renderer_sha256"]),
                           (Path(gan_module.__file__), cfg["generator_sha256"]),
                           (Path(predict.__file__), cfg["inference_sha256"]),
                           (predict.DEFAULT_WEIGHTS, cfg["sources"]["gan_weights"])]:
        if sha(path) != required:
            raise ValueError(f"Frozen source mismatch: {path}")
    model = predict.load_model(device="cuda")
    folder = Path(renderer.__file__).parent
    settings = {c: read_json(folder / (c + ".json")) for c in cfg["conditions"]}
    stamps = {c: sha(folder / (c + ".json")) for c in cfg["conditions"]}
    signature = sha(args.config)
    prior = ROOT / "logs/runs/sunny-c07-head-to-head-v1"
    warm = False
    cells = []
    for split, fid, row in selected(cfg):
        raw, other = [read_png(DATA / side / (fid + ".png"), row[side + "_sha256"], rgb=True)
                      for side in ("left","right")]
        roi = np.s_[:cfg["height"], :cfg["width"]]
        if not warm:
            predict.restore_rgb(model, raw[roi])
            torch.cuda.synchronize()
            warm = True
        for condition in cases(cfg):
            dest = cell_dir(cfg, "mono", split, fid, condition)
            checkpoint = dest / "mono.json"
            if checkpoint.is_file():
                state = read_json(checkpoint)
                if state["config_sha256"] != signature:
                    raise ValueError("Mismatched checkpoint configuration")
                for filename, digest in state["files"].items():
                    checked_png(dest / filename, digest)
                cells.append(state)
                continue
            if condition == "clean":
                a, b = raw[roi], other[roi]
                ml = mr = np.zeros(a.shape[:2], bool)
            else:
                a, ml, _, _ = renderer.generate(raw, settings[condition], fid, "L", cfg["replicate"])
                b, mr, _, _ = renderer.generate(other, settings[condition], fid, "R", cfg["replicate"])
            if (a.shape != (cfg["height"],cfg["width"],3) or not np.array_equal(a[~ml], raw[roi][~ml])
                    or not np.array_equal(b[~mr], other[roi][~mr])):
                raise ValueError(f"Input/mask mismatch in {fid} {condition}")
            files = {name: write_png(dest / name, im) for name, im in
                     [("input.png",a), ("right.png",b), ("mask.png",ml.astype(np.uint8)*255),
                      ("right-mask.png",mr.astype(np.uint8)*255)]}
            a = checked_png(dest / "input.png", files["input.png"])
            elapsed = allocated = reserved = None
            reused = split == "dev" and condition.startswith("c07")
            if reused:
                old = prior / f"{cfg['frames']['dev'].index(fid)+1:02}"
                old_rec = next(v for v in read_json(old / "scores.json") if v["method"] == "gan")
                if files["input.png"] != old_rec["input_sha256"] or files["right.png"] != sha(old / "right_dirty.png"):
                    raise ValueError("C07 input differs from the existing pilot")
                out = checked_png(old / "gan.png", old_rec["sha256"])
            else:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = predict.restore_rgb(model, a)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                allocated = torch.cuda.max_memory_allocated()
                reserved = torch.cuda.max_memory_reserved()
            files["gan.png"] = write_png(dest / "gan.png", out)
            state = dict(split=split, frame=fid, condition=condition, files=files, config_sha256=signature,
                         seconds=elapsed, allocated_bytes=allocated, reserved_bytes=reserved, reused_c07=reused)
            write_json(checkpoint, state)
            cells.append(state)
            print(len(cells), split, fid[-12:], condition, flush=True)
    write_json(log_dir(cfg, "mono") / "index.json",
               dict(cells=cells, condition_sha256=stamps, torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), cv2=cv2.__version__,
                    numpy=np.__version__, source_sha256=sha(Path(__file__))))


if __name__ == "__main__":
    main()
