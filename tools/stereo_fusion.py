"""Classical two-view fusion for rectified Sunny RGB pairs. No scoring inputs."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/sunny_fusion_v1.json"
DEFAULTS = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))


def local_mean(image, radius):
    size = 2 * radius + 1
    return cv2.boxFilter(image, -1, (size, size), borderType=cv2.BORDER_REPLICATE)


def fuse(left, aligned, valid):
    """Favor a donor consistent with nearby colors corroborated by both eyes."""
    a = left.astype(np.float32)
    b = aligned.astype(np.float32)
    if not valid.any():
        return left.copy(), np.zeros(left.shape[:2], np.float32)
    offset = np.median((a-b)[valid], axis=0)
    donor = np.clip(b + offset, 0, 255)
    delta = np.abs(a-donor).mean(axis=2)
    agree = valid * np.clip(1 - delta / DEFAULTS["agreement_width"], 0, 1)
    mid = (a+donor)*0.5
    # Compare each hypothesis against color distributions of locally agreeing pixels.
    # Quantized color support avoids averaging across foreground/background boundaries.
    support = np.zeros_like(delta)
    for channel in range(3):
        left_c = a[:,:,channel]
        right_c = donor[:,:,channel]
        ac = np.zeros_like(delta)
        bc = np.zeros_like(delta)
        for center in range(0, 257, DEFAULTS["bin_step"]):
            weight = agree * np.maximum(0, 1-np.abs(mid[:, :, channel] - center) / DEFAULTS["color_bandwidth"])
            frequency = local_mean(weight, DEFAULTS["radius"])
            ac += frequency * np.maximum(0,1-np.abs(left_c - center) / DEFAULTS["bin_step"])
            bc += frequency * np.maximum(0,1-np.abs(right_c - center) / DEFAULTS["bin_step"])
        support += (bc-ac)/3
    confidence = np.clip((local_mean(support, DEFAULTS["confidence_radius"]) - DEFAULTS["support_min"]) / DEFAULTS["support_ramp"], 0, 1)
    alpha = valid * confidence * np.clip((delta - DEFAULTS["disagreement_min"]) / DEFAULTS["disagreement_ramp"], 0, 1)
    result = np.rint(a + alpha[:,:,None]*(donor-a)).clip(0,255).astype(np.uint8)
    return result, alpha


def restore_pair(left, right, binary, *, return_geometry=False):
    if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
        raise ValueError("Expected equal-size RGB stereo images")
    shifted = cv2.warpAffine(right, np.float32([[1, 0, 0], [0, 1, DEFAULTS["right_down_px"]]]),
                             right.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)
    binary = Path(binary).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, image in (("left",left),("right",shifted)):
            Image.fromarray(image).save(folder/(name+".png"))
        if os.name == "nt":
            def linux(path):
                path = path.resolve()
                return "/mnt/" + path.drive[0].lower() + "/" + "/".join(path.parts[1:])
            # Independent Windows benchmark drivers share this Ubuntu VM.
            # flock releases the lock automatically when the SPS command exits.
            cmd = ["wsl", "-d", "Ubuntu-22.04", "--cd", linux(folder), "--",
                   "flock", "-x", "/tmp/martini-blue-sps.lock", "sh",
                   linux(Path(__file__).with_name("sps_memory_guard.sh")), linux(binary)]
        else:
            cmd = [str(binary)]
        subprocess.run(cmd+["left.png","right.png"], cwd=folder, check=True)
        raw = np.array(Image.open(folder/"left_left_disparity.png"))
    if raw.shape != left.shape[:2] or raw.dtype != np.uint16:
        raise ValueError("SPS returned an unexpected disparity image")
    disparity = raw.astype(np.float32)/256
    y,x = np.indices(raw.shape,dtype=np.float32)
    valid = (raw>0) & (x>=disparity)
    aligned = cv2.remap(shifted,np.where(valid,x-disparity,-1),y,cv2.INTER_LINEAR)
    out,alpha = fuse(left,aligned,valid)
    if return_geometry:
        return out,alpha,aligned,valid,disparity
    return out,alpha,aligned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left","right","binary","output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--alpha", type=Path, help="Optional 16-bit right-eye weight PNG")
    parser.add_argument("--aligned", type=Path, help="Optional right RGB warped into the left view")
    args = parser.parse_args()
    left,right = (np.array(Image.open(p).convert("RGB")) for p in (args.left,args.right))
    restored,alpha,aligned = restore_pair(left,right,args.binary)
    Image.fromarray(restored).save(args.output)
    if args.alpha:
        Image.fromarray(np.rint(alpha*65535).astype(np.uint16)).save(args.alpha)
    if args.aligned:
        Image.fromarray(aligned).save(args.aligned)
