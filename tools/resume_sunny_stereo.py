"""Resume one of the two frozen Sunny runs from its verified checkpoint archive."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "water": ("sunny-context-water-test402-v2", "validate_context.py", "eval", 253),
    "materials": ("sunny-material-pilot12-v1", "validate_material_grid.py", "pilot", 124),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=RUNS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    parent, script, split, expected = RUNS[args.experiment]
    record = json.loads((ROOT/"logs/runs"/parent/"record.json").read_text())
    assert record["exit_code"] != 0
    assert hashlib.sha256(args.config.read_bytes()).hexdigest() == record["config"]["sha256"]
    checkpoint = ROOT/"logs/runs/sunny-checkpoints-253-124"
    hashes = json.loads((checkpoint/"sha256.json").read_text())
    original = ROOT/"artifacts/runs"/parent/"frames"
    args.out.mkdir(parents=True, exist_ok=False)
    prefix = parent+"/frames/"
    with zipfile.ZipFile(checkpoint/"scores.zip") as archive:
        names = [name for name in archive.namelist() if name.startswith(prefix)]
        assert len(names) == expected
        for name in names:
            relative = Path(name[len(prefix):])
            assert not relative.is_absolute() and ".." not in relative.parts
            blob = archive.read(name)
            assert hashlib.sha256(blob).hexdigest() == hashes[name]
            target = args.out/relative
            target.parent.mkdir(exist_ok=True,parents=True)
            target.write_bytes(blob)
    for image in original.rglob("*.jpg"):
        target = args.out/image.relative_to(original)
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(image,target)
    print(f"Verified and restored {expected} checkpoints from {parent}",flush=True)
    subprocess.run([sys.executable, str(ROOT/"tools"/script), "--config", str(args.config),
                    "--split", split, "--binary","artifacts/upstream/sps-2702e4d4/spsbin",
                    "--out", str(args.out), "--workers","1"],cwd=ROOT,check=True)


if __name__ == "__main__":
    main()
