"""Files and fixed manifest selections shared by the Sunny water comparison."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/DrivingStereo/Sunny"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def write_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    Image.fromarray(array).save(temp, format="PNG")
    temp.replace(path)
    return sha(path)


def load_png(path):
    with Image.open(path) as image:
        return np.array(image)


def checked_png(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Image checksum mismatch: {path}")
    return load_png(path)


def selected(cfg):
    with (ROOT / "manifests/sunny-v1.csv").open() as file:
        rows = list(csv.DictReader(file))
    by_id = {row["frame_id"]: row for row in rows}
    test = [row["frame_id"] for row in rows if row["split"] == "test"]
    ranks = [int((i + 0.5) * len(test) / 6) for i in range(6)]
    if [test[i] for i in ranks] != cfg["frames"]["test"]:
        raise ValueError("Test set differs from the six preselected time bins")
    for split, ids in cfg["frames"].items():
        for fid in ids:
            if by_id[fid]["split"] != split:
                raise ValueError(f"Manifest split mismatch for {fid}")
            yield split, fid, by_id[fid]


def frames_dir(cfg, stage):
    return ROOT / "artifacts/runs" / cfg["runs"][stage] / "frames"


def log_dir(cfg, stage):
    return ROOT / "logs/runs" / cfg["runs"][stage]


def cases(cfg):
    return ["clean", *cfg["conditions"]]


def right_cases(condition):
    return ["clean"] if condition == "clean" else ["clear", "dirty"]


def cell_dir(cfg, stage, split, fid, condition):
    return frames_dir(cfg, stage) / split / fid / condition
