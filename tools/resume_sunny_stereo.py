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
    parser.add_argument("--use-latest", action="store_true",
                        help="Also import audited results of the subsequent failed serial run")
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
    if args.use_latest:
        from audit_stereo_results import audit
        newer = {"water":"sunny-context-water-test402-v3","materials":"sunny-material-pilot12-v2"}[args.experiment]
        newer_record = json.loads((ROOT/"logs/runs"/newer/"record.json").read_text())
        assert newer_record["exit_code"] != 0 and newer_record["config"]["sha256"] == record["config"]["sha256"]
        audit(newer, "water-test" if args.experiment == "water" else "material-pilot", True)
        recent = ROOT/"artifacts/runs"/newer/"frames"
        for path in recent.rglob("*.json"):
            dest = args.out/path.relative_to(recent)
            if dest.exists():
                assert dest.read_bytes() == path.read_bytes()
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,dest)
        original = recent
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
