"""Plot two measured runs on the same synthetic pair. Only inputs with matching hashes are compared."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE = "#F7F9FA"
DARK = "#173045"
MUTED = "#435D71"
RULE = "#BBCDD6"
ORANGE, PINK, MINT = "#FF9C64", "#FF95C9", "#38EADA"
SHARED = ("left", "right", "mask_left", "mask_right", "clean_left", "clean_right")


def read_run(folder):
    meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    images, hashes = {}, {}
    for name in (*SHARED, "restored"):
        path = folder / f"{name}.png"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["files_sha256"][path.name]:
            raise ValueError(f"Image hash disagrees with its recorded run: {path}")
        hashes[name] = digest
        with Image.open(path) as frame:
            images[name] = np.array(frame)
    return images, hashes, meta


def available_fonts():
    for regular, bold, korean in [
        ("malgun.ttf", "malgunbd.ttf", True),
        ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc", True),
        ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", False),
        ("Arial.ttf", "Arial Bold.ttf", False),
    ]:
        try:
            ImageFont.truetype(regular, 20)
            ImageFont.truetype(bold, 20)
            return regular, bold, korean
        except OSError:
            continue
    return None, None, False


def donor_accuracy(folder, images, meta):
    # Evaluate only after both methods have run; keep all eligible points in the denominator.
    shift = meta["geometry"]["true_background_disparity_px"]
    if not float(shift).is_integer():
        raise ValueError("This audit assumes the control's integer background displacement")
    y, x = np.indices(images["mask_left"].shape)
    true_x = x - int(shift)
    eligible = ((images["mask_left"] != 0) & (true_x >= 0) & (true_x < x.shape[1])
                & (images["mask_right"][y, true_x.clip(0, x.shape[1]-1)] == 0))
    path = folder / "correspondence.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["files_sha256"][path.name]:
        raise ValueError("Correspondence data differs from the recorded run")
    with np.load(path, allow_pickle=False) as fields:
        selected = fields["donor_x"]
    hit = eligible & (np.abs(selected - true_x) <= 1)
    exact = eligible & np.all(images["restored"] == images["clean_left"], axis=2)
    return {"visible_occluded_pixels": int(eligible.sum()), "selected_within_1px": int(hit.sum()),
            "rgb_exact": int(exact.sum()), "both": int((hit & exact).sum())}


def symbol(draw, point, shape, color, scale=1):
    x, y = (int(round(v)) for v in point)
    r = round(11 * scale)
    for ink, thickness in [(DARK, 6), (color, 3)]:
        thickness = max(1, round(thickness * scale))
        if shape == "ring":
            draw.arc((x-r, y-r, x+r, y+r), start=0, end=359, fill=ink, width=thickness)
        elif shape == "diamond":
            draw.line([(x, y-r), (x+r, y), (x, y+r), (x-r, y), (x, y-r)],
                      fill=ink, width=thickness)
        else:
            gap = max(3, r // 2)
            for axis in ((1, 0), (0, 1)):
                for sign in (-1, 1):
                    a, b = axis[0]*sign, axis[1]*sign
                    draw.line((x+gap*a, y+gap*b, x+r*a, y+r*b), fill=ink, width=thickness)


def render(v1, v2, output):
    a, ha, ma = read_run(v1)
    b, hb, mb = read_run(v2)
    if any(ha[name] != hb[name] for name in SHARED):
        raise ValueError("Stereo inputs, masks and clean references must be identical in both runs")
    probe = ma["probe"]
    for name in ("left_xy", "true_right_glass_xy", "true_right_background_xy"):
        if probe[name] != mb["probe"][name]:
            raise ValueError(f"Runs disagree on probe geometry: {name}")
    x, y = probe["left_xy"]
    xyz = probe["true_right_background_xy"]
    glass, v1_x, v2_x = probe["true_right_glass_xy"][0], probe["selected_right_x"], mb["probe"]["selected_right_x"]
    w, h = a["left"].shape[1], a["left"].shape[0]
    mask = a["mask_left"] != 0
    if not mask.any():
        raise ValueError("Empty ground-truth stain mask")

    def mae(rgb):
        return float(np.abs(rgb[mask].astype(np.int16) - a["clean_left"][mask]).mean())

    dirty, e1, e2 = mae(a["left"]), mae(a["restored"]), mae(b["restored"])
    for actual, recorded in [(dirty, ma["regions"]["true_stain"]["before_mae_0_255"]),
                             (e1, ma["regions"]["true_stain"]["after_mae_0_255"]),
                             (e2, mb["regions"]["true_stain"]["after_mae_0_255"])]:
        if not np.isclose(actual, recorded, rtol=0, atol=1.e-5):
            raise ValueError("Masked RGB error recomputed from PNGs disagrees with recorded MAE")

    regular, bold_font, use_ko = available_fonts()

    def tr(ko, en):
        return ko if use_ko else en

    @lru_cache(maxsize=32)
    def font(size, bold):
        face = bold_font if bold else regular
        return ImageFont.truetype(face, size) if face else ImageFont.load_default(size=size)

    width, margin, gap = 1500, 44, 24
    panel_w = (width-2*margin-gap)//2
    panel_h = round(h * panel_w / w)
    panel_y = 152
    note_y = panel_y + panel_h + 16
    title_y, captions = note_y+66, note_y+119
    tile_gap = 16
    tile_w = (width-2*margin-3*tile_gap)//4
    tile_h = round(tile_w*0.73)
    tile_y = captions + 36
    footer = tile_y + tile_h + 15
    sheet = Image.new("RGB", (width, footer+76), BASE)
    draw = ImageDraw.Draw(sheet)

    def text(x0, y0, words, size=22, color=DARK, bold=False):
        draw.text((x0, y0), words, fill=color, font=font(size, bold), anchor="lt")

    text(margin, 22, tr("왼쪽에서 가린 별을 오른쪽 영상으로 복원하기", "Restoring a hidden star from the right camera"),
         40, bold=True)
    text(margin, 82, tr(f"{w} × {h} 합성 스테레오  ·  왼쪽 ({x}, {y})에 가려진 배경의 정답 위치는 오른쪽 ({xyz[0]:g}, {xyz[1]:g})",
                       f"{w} × {h} synthetic stereo   ·   Left target ({x}, {y}) maps to right background ({xyz[0]:g}, {xyz[1]:g})"),
         22, MUTED)
    positions = (margin, width-margin-panel_w)
    text(positions[0], 123, tr("왼쪽 카메라", "Left camera"), 23, bold=True)
    text(positions[1], 123, tr("오른쪽 카메라", "Right camera"), 23, bold=True)
    for start, name in zip(positions, ("left", "right")):
        pic = Image.fromarray(a[name]).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        sheet.paste(pic, (start, panel_y))
        draw.rectangle((start-1, panel_y-1, start+panel_w, panel_y+panel_h), outline=RULE)

    def fieldpoint(side, cx, cy):
        return (positions[side]+(cx+0.5)*panel_w/w, panel_y+(cy+0.5)*panel_h/h)

    symbol(draw, fieldpoint(0, x, y), "ring", ORANGE)
    for loc, shape, color in [(glass, "ring", ORANGE), (v1_x, "cross", PINK), (v2_x, "diamond", MINT)]:
        if loc is not None:
            symbol(draw, fieldpoint(1, loc, y), shape, color)
    symbol(draw, (margin+12, note_y+12), "ring", ORANGE)
    text(margin+38, note_y, tr("유리 얼룩 뒤에 숨은 기준점", "Occluded reference point"))
    legend = [(0, "ring", ORANGE, tr("유리", "Glass"), glass), (218, "cross", PINK, "v1", v1_x),
              (426, "diamond", MINT, "v2", v2_x)]
    for offset, shape, color, name, value in legend:
        lx = positions[1]+offset
        symbol(draw, (lx+12, note_y+12), shape, color)
        coord = f"x = {value:.2f}" if value is not None else tr("미검출", "unavailable")
        text(lx+32, note_y, f"{name}  {coord}", 20)

    draw.line((margin, title_y-19, width-margin, title_y-19), fill=RULE, width=2)
    text(margin, title_y, tr("같은 왼쪽 영역을 확대한 결과", "Identical left-view crops"), 29, bold=True)
    yy, xx = np.nonzero(mask)
    ry = int(max(36, y-yy.min()+5, yy.max()-y+5))
    rx = int(max(round(ry*tile_w/tile_h), x-xx.min()+5, xx.max()-x+5))
    ry = int(max(ry, round(rx*tile_h/tile_w)))
    crop_box = (x-rx, y-ry, x+rx+1, y+ry+1)
    for i, (name, pixels) in enumerate([
        (tr("오염 입력", "Occluded input"), a["left"]),
        (tr("v1 · 원법 재현", "v1 · paper reproduction"), a["restored"]),
        (tr("v2 · 주변 시차 중앙값", "v2 · local median disparity"), b["restored"]),
        (tr("깨끗한 정답", "Clean reference"), a["clean_left"]),
    ]):
        left_edge = margin+i*(tile_w+tile_gap)
        text(left_edge, captions, name, 23, bold=True)
        tile = Image.fromarray(pixels).crop(crop_box).resize((tile_w,tile_h), Image.Resampling.NEAREST)
        sheet.paste(tile, (left_edge, tile_y))
        draw.rectangle((left_edge-1, tile_y-1, left_edge+tile_w, tile_y+tile_h), outline=RULE)

    draw.rectangle((0,footer,width-1,sheet.height-1), fill=DARK)
    text(margin, footer+24, tr("오염 영역 RGB MAE   (0–255, 낮을수록 좋음)",
                              "RGB MAE inside true stain   (0–255, lower is better)"),
         21, "#FAFDFF", True)
    for pos, heading, value in [(696, tr("입력", "Input"), dirty), (958, "v1", e1), (1201, "v2", e2)]:
        text(pos, footer+22, f"{heading}   {value:.2f}", 25, "#FFFFFF", True)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, format="PNG")
    report = {"input_sha256": {n: ha[n] for n in SHARED},
              "denominator": "all left stain pixels whose true right background donor is clear and in bounds",
              "v1": donor_accuracy(v1, a, ma), "v2": donor_accuracy(v2, b, mb)}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.v1, args.v2, args.output)
