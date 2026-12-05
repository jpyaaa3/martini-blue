"""Score paired 8-bit RGB restoration against the unchanged contaminated input."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def error_sums(clean, image, wet):
    error = np.abs(np.subtract(image, clean, dtype=np.int16))
    inside = int(error[wet].sum(dtype=np.int64))
    return inside, int(error.sum(dtype=np.int64)) - inside


def score_pair(clean, contaminated, restored, wet):
    for image in (clean, contaminated, restored):
        if image.dtype != np.uint8 or image.shape != clean.shape:
            raise ValueError("Expected three uint8 RGB images with identical shapes")
    if clean.ndim != 3 or clean.shape[2] != 3:
        raise ValueError("Expected RGB channels")
    if wet.shape != clean.shape[:2] or wet.dtype != np.bool_ or not wet.size:
        raise ValueError("Expected a nonempty boolean mask matching the image dimensions")

    wet_pixels = int(np.count_nonzero(wet))
    dry_pixels = wet.size - wet_pixels
    channels = 3 * wet.size
    input_in, input_out = error_sums(clean, contaminated, wet)
    result_in, result_out = error_sums(clean, restored, wet)
    saved = input_in - result_in
    damaged = result_out - input_out
    return {
        "wet_pixels": wet_pixels,
        "dry_pixels": dry_pixels,
        "input_abs_error_sum": {"inside": input_in, "outside": input_out},
        "output_abs_error_sum": {"inside": result_in, "outside": result_out},
        "input_full_mae": (input_in + input_out) / channels,
        "output_full_mae": (result_in + result_out) / channels,
        "inside_gain": saved / (3 * wet_pixels) if wet_pixels else None,
        "outside_damage": damaged / (3 * dry_pixels) if dry_pixels else None,
        "net_gain": (saved - damaged) / channels,
    }


def read_roi(path, mask=False):
    with Image.open(path) as image:
        if image.format != "PNG" or image.size not in ((1758, 800), (1756, 800)):
            raise ValueError(f"{path}: expected a Sunny 1758x800 or 1756x800 PNG")
        if image.mode not in (("1", "L") if mask else ("RGB",)):
            raise ValueError(f"{path}: expected {'binary mask' if mask else '8-bit RGB'}")
        data = np.asarray(image.crop((0, 0, 1756, 800)))
    if mask:
        values = set(np.unique(data).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(f"{path}: expected a binary mask")
        return data != 0
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "input", "output", "mask"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = score_pair(read_roi(args.clean), read_roi(args.input),
                        read_roi(args.output), read_roi(args.mask, mask=True))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
