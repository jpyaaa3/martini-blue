"""Run a command in the repository and retain a provenance record and console log."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("manifests/sunny-v1.csv")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_record(path, record):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                            dir=path.parent, delete=False) as tmp:
        json.dump(record, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, help="unique lowercase run identifier")
    parser.add_argument("--config", type=Path, help="optional configuration file relative to repo root")
    parser.add_argument("--manifest", default=MANIFEST.as_posix(),
                        help="data manifest relative to repo root; use 'none' for a generated scene")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    reserved = re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", args.id)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", args.id) or reserved:
        parser.error("use a portable ID of 1-80 lowercase letters, digits, hyphens or underscores")
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("provide the command after --")
    argv = args.command[1:]
    executable = sys.executable if argv[0] == "python" else argv[0]
    config = None
    if args.config is not None:
        path = (ROOT / args.config).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            parser.error("--config must name a file inside the repository")
        config = {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path)}

    record_file = ROOT / "logs" / "runs" / args.id / "record.json"
    console = ROOT / "artifacts" / "runs" / args.id / "console.log"
    manifest_path, manifest_hash = None, None
    if args.manifest != "none":
        source = (ROOT / args.manifest).resolve()
        if not source.is_relative_to(ROOT) or not source.is_file():
            parser.error("--manifest must be 'none' or a file inside the repository")
        manifest_path = source.relative_to(ROOT).as_posix()
        manifest_hash = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    record = {
        "schema_version": 1, "id": args.id, "status": "running", "started_utc": utc_now(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty_before_run": bool(git("status", "--porcelain", "--untracked-files=normal")),
        "manifest": manifest_path,
        "manifest_sha256_lf": manifest_hash,
        "platform": platform.platform(), "python_version": platform.python_version(),
        "argv": argv, "executable": executable, "config": config,
        "console_path": console.relative_to(ROOT).as_posix(),
    }
    if console.parent.exists():
        parser.error(f"run artifacts already exist: {args.id}")
    try:
        record_file.parent.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"run ID already recorded: {args.id}")
    console.parent.mkdir(parents=True, exist_ok=False)
    write_record(record_file, record)
    print(f"[{args.id}] running; log: {record['console_path']}", flush=True)
    signal.signal(signal.SIGTERM, interrupt)
    with console.open("xb") as out:
        try:
            proc = subprocess.run([executable, *argv[1:]], cwd=ROOT,
                                  stdout=out, stderr=subprocess.STDOUT)
            code = proc.returncode
            status = "success" if code == 0 else "failed"
            if code < 0:
                status, code = "interrupted", 128 - code
        except KeyboardInterrupt:
            status, code = "interrupted", 130
        except OSError as exc:
            out.write((str(exc) + "\n").encode("utf-8", errors="replace"))
            status, code = "failed", 127 if isinstance(exc, FileNotFoundError) else 126
    record.update(status=status, ended_utc=utc_now(), exit_code=code, console_sha256=file_hash(console))
    write_record(record_file, record)
    print(f"[{args.id}] {status} ({code}); {record_file.relative_to(ROOT).as_posix()}")
    return code


if __name__ == "__main__":
    sys.exit(main())
