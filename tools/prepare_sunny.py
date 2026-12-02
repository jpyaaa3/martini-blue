"""Fetch or verify the team's original DrivingStereo Sunny stereo and disparity PNGs."""

import argparse
import hashlib
import http.client
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from sunny_manifest import CALIBRATION_HASH, FRAME_ID, SEQUENCE, build, sha256


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "data" / "DrivingStereo" / "Sunny"
MANIFEST = REPO / "manifests" / "sunny-v1.csv"
CHUNK = 1024 * 1024
# Official Sunny full-size archives and the matching full-image train calibration.
ARCHIVES = {
    "left": ("left-image-full-size", "13GUW5uZnPw_Mmyz4APaPMK_fGHuoF4sr",
             1083182264, "d617d323b2a6e7332bc87511581e5c8e21fe4fd1c3893ccdabbcb9eff99dff14"),
    "right": ("right-image-full-size", "1AfyYZz_UaydIUHhCKEsD0g_CFgsuGngJ",
              877918606, "6e3ea737d6ed44e7253997208e023c469cbdfd16a115a270fce8178e9a1ece0d"),
    "disparity": ("disparity-map-full-size", "1p0qXvl3sTyfk934fGFOW9GFXrT83dPgH",
                  151443813, "b097b634f4c24b8a893ab6776a2c7b313a8c9a027cba2d6e39a4b261d7ed0046"),
}
CALIBRATION_ID = "1sbQmThsrCSQZAKBPbgz6Tq5RWJudqcsu"


def verify(root):
    actual = build(root)
    if MANIFEST.read_text(encoding="ascii") != actual:
        raise ValueError(f"{root}: image hashes or split assignments differ from {MANIFEST}")
    fingerprint = hashlib.sha256(actual.encode("ascii")).hexdigest()
    print(f"Verified 500 stereo pairs, 500 disparity maps and calibration. Manifest SHA-256: {fingerprint}")


def download(file_id, destination, size, checksum):
    url = "https://drive.usercontent.google.com/download?export=download&confirm=t&id=" + file_id
    for attempt in range(3):
        offset = destination.stat().st_size if destination.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.headers.get_content_type() == "text/html":
                    raise ValueError(f"Google Drive did not serve {destination.name}. Check its public download quota.")
                mode = "wb"
                if response.status == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                        raise ValueError(f"Unexpected byte range for {destination.name}")
                    mode = "ab"
                with destination.open(mode) as out:
                    shutil.copyfileobj(response, out, CHUNK)
            if destination.stat().st_size != size:
                raise OSError(f"Incomplete download of {destination.name}")
            break
        except (OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    if sha256(destination) != checksum:
        raise ValueError(f"SHA-256 mismatch: {destination.name}")


def extract_images(archive, folder, original_dir):
    folder.mkdir()
    seen = set()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if member.is_dir():
                continue
            path = PurePosixPath(member.filename)
            if (path.parent != PurePosixPath("sunny", original_dir)
                    or path.suffix != ".png" or not FRAME_ID.fullmatch(path.stem)
                    or path.name in seen):
                raise ValueError(f"Unexpected or duplicate archive entry: {member.filename}")
            seen.add(path.name)
            with source.open(member) as src, (folder / path.name).open("xb") as dest:
                shutil.copyfileobj(src, dest, CHUNK)
    if len(seen) != 500:
        raise ValueError(f"{archive.name}: expected 500 PNGs, found {len(seen)}")


def fetch(root):
    if root.exists() or root.is_symlink():
        verify(root)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sunny-", dir=root.parent) as tmp:
        stage = Path(tmp) / "Sunny"
        stage.mkdir()
        for side, (original_dir, file_id, size, checksum) in ARCHIVES.items():
            archive = Path(tmp) / (original_dir + ".zip")
            print(f"Downloading {archive.name} ({size:,} bytes)", flush=True)
            download(file_id, archive, size, checksum)
            extract_images(archive, stage / side, original_dir)
            archive.unlink()
        calib = stage / "calibration" / (SEQUENCE + ".txt")
        calib.parent.mkdir()
        download(CALIBRATION_ID, calib, 1507, CALIBRATION_HASH)
        verify(stage)
        try:
            if root.exists() or root.is_symlink():
                verify(root)
                return
            stage.rename(root)
        except OSError:
            # A concurrent fetch can publish a complete directory first.
            if not root.exists():
                raise
            verify(root)
    print(f"Dataset ready: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "fetch"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="dataset directory containing left, right, disparity and calibration")
    args = parser.parse_args()
    try:
        if args.action == "verify":
            verify(args.root)
        else:
            fetch(args.root)
    except (OSError, ValueError, http.client.IncompleteRead, zipfile.BadZipFile) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
