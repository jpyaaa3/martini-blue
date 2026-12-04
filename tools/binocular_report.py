"""Render one two-column, three-row sheet per stereo pair from saved RGB files."""
import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Clean left", "Clean right", "Contaminated left", "Contaminated right",
          "Right aligned to left", "Restored left")


def render(folder, frame_id, destination):
    data = ROOT / "data/DrivingStereo/Sunny"
    inputs = [data / side / (frame_id + ".png") for side in ("left", "right")]
    inputs.extend(folder / (name + ".png") for name in ("left", "right", "aligned_right", "restored"))
    with Image.open(inputs[-1]) as restored:
        w, h = restored.size
    tile_w = 878
    tile_h = round(tile_w * h / w)
    # Same intrinsics and row coordinates in the rectified Sunny pair.
    calib = data / "calibration" / (frame_id.split("_")[0] + ".txt")
    fields = dict(line.split(":", 1) for line in calib.read_text().splitlines() if ":" in line)
    left_p = list(map(float, fields["P_rect_101"].split()))
    right_p = list(map(float, fields["P_rect_103"].split()))
    depth_m = 20
    shift = (left_p[3] - right_p[3]) / depth_m + left_p[2] - right_p[2]
    start = math.ceil(shift)
    bounds = (round(start*tile_w/w), 0, tile_w-1, tile_h-1)
    red = (255, 42, 42)
    band = 36
    sheet = Image.new("RGB", (2 * tile_w, 3 * (tile_h + band)), "#17232b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    for i, (path, label) in enumerate(zip(inputs, LABELS)):
        x, y = i % 2 * tile_w, i // 2 * (tile_h + band)
        with Image.open(path) as src:
            if src.height != h or src.width < w or (i >= 2 and src.width != w):
                raise ValueError(f"Incompatible reporting ROI: {path}")
            tile = src.crop((0, 0, w, h)).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        draw.text((x + 10, y + 3), label, font=font, fill="white")
        if i >= 4:
            ImageDraw.Draw(tile).rectangle(bounds, outline=red, width=2)
            draw.line((x+tile_w-335, y+18, x+tile_w-305, y+18), fill=red, width=3)
            draw.text((x+tile_w-296, y+5), f"Geometric overlap at {depth_m} m", font=font, fill="white")
        sheet.paste(tile, (x, y + band))
    sheet.save(destination, quality=94, subsampling=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.run / "frames.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            index = f"{int(row['index']):02d}"
            render(args.run / index, row["frame_id"], args.output / (index + ".jpg"))
