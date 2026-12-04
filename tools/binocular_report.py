"""Render one two-column, three-row sheet per stereo pair from saved RGB files."""
import argparse
import csv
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
