"""Build or check the frozen DrivingStereo Sunny v1 split using the standard library."""

import argparse
import csv
import hashlib
import io
import re
from pathlib import Path


SEQUENCE = "2018-10-19-09-30-39"
CALIBRATION_HASH = "e1d1a24055a8d317e07aac274377691023bde59d0c865693b3bbb25e3d2fb73d"
SIDES = ("left", "right", "disparity")
FRAME_ID = re.compile(r"2018-10-19-09-30-39_(2018-10-19-\d{2}-\d{2}-\d{2}-\d{3})")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split(timestamp):
    if timestamp < "2018-10-19-09-40-00-000":
        return "dev"
    if timestamp < "2018-10-19-09-41-00-000":
        return "guard"
    return "test"


def build(root):
    calib = root / "calibration" / (SEQUENCE + ".txt")
    if sha256(calib) != CALIBRATION_HASH:
        raise ValueError(f"Calibration checksum differs: {calib}")
    files = {side: {p.stem: p for p in (root / side).glob("*.png")} for side in SIDES}
    ids = sorted(files["left"])
    if len(ids) != 500 or any(set(files[side]) != set(ids) for side in SIDES):
        raise ValueError("Expected 500 matching left/right/disparity PNG filenames")
    assignments = {}
    for name in ids:
        match = FRAME_ID.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected sequence or timestamp: {name}")
        assignments[name] = split(match.group(1))
    dev = [name for name in ids if assignments[name] == "dev"]
    counts = {part: list(assignments.values()).count(part) for part in ("dev", "guard", "test")}
    if counts != {"dev": 87, "guard": 11, "test": 402}:
        raise ValueError(f"Unexpected split sizes: {counts}")
    # Twelve evenly spaced chronological ranks, including both ends of development.
    pilot = {dev[i * (len(dev) - 1) // 11] for i in range(12)}
    result = io.StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(["frame_id", "split", "pilot"] + [f"{side}_sha256" for side in SIDES])
    for name in ids:
        writer.writerow([name, assignments[name], int(name in pilot)] +
                        [sha256(files[side][name]) for side in SIDES])
    return result.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--write", action="store_true", help="write the generated manifest")
    args = parser.parse_args()
    contents = build(args.dataset)
    if args.write:
        args.manifest.write_bytes(contents.encode("ascii"))
    elif args.manifest.read_text(encoding="ascii") != contents:
        raise SystemExit("Manifest differs from dataset bytes or split assignments")
    print("500 frames | dev 87 (12 pilot) | guard 11 | test 402")
    print("Manifest SHA-256 (LF):", hashlib.sha256(contents.encode("ascii")).hexdigest())


if __name__ == "__main__":
    main()
