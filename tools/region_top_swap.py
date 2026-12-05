import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from region_eye_swap import DATA, ROOT, crop, detect, read_png, single_drop
from region_ring_swap import local_score


def estimate(score, center):
    baseline = local_score(score, center, 12)
    excess = crop(score, center, 48).astype(float) - baseline["ring"]
    k = int(np.ceil(excess.size / 10))
    indices = np.argsort(-excess.ravel(), kind="stable")[:k]
    selected = np.zeros(excess.shape, bool)
    selected.flat[indices] = True
    return selected, dict(full=baseline["relative"], top=float(excess[selected].mean()),
                          ring=baseline["ring"], count=int(selected.sum()),
                          ties=int((excess == excess.flat[indices[-1]]).sum()))


def panel(rgb, center, selected=None, truth=None):
    patch = crop(rgb, center, 60).copy()
    if selected is not None:
        inner = patch[12:-12, 12:-12]
        inner[selected] = 0.24 * inner[selected] + 0.76 * np.array([255, 202, 0])
        if truth is not None:
            contour, _ = cv2.findContours(crop(truth, center, 60).astype("uint8"),
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(patch, contour, -1, (0, 255, 240), 1)
        cv2.rectangle(patch, (11, 11), (109, 109), (210, 210, 210), 1)
    return Image.fromarray(patch).resize((242, 242), Image.Resampling.NEAREST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    source = parser.parse_args().upstream.read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == "9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a"
    block = compile(source[source.index("def K_Means"):source.index("# Converting x,y")], "upstream", "exec")
    cv2.setNumThreads(1)
    runs = ROOT / "logs/runs"
    prev = json.loads((runs / "sunny-region-eye-swap-v1/results.json").read_text())
    rings = json.loads((runs / "sunny-region-ring-swap-v1/results.json").read_text())
    out = runs / "sunny-region-top10-swap-v1"
    out.mkdir(exist_ok=True)
    fid = prev["frame"]
    with (ROOT / "manifests/sunny-v1.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["frame_id"] == fid)
    clean = [read_png(DATA / eye / (fid + ".png"), row[eye + "_sha256"], rgb=True) for eye in ("left", "right")]
    clean_maps = [detect(im, block)[0] for im in clean]
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 19)
    results = {}
    for site, record in prev["sites"].items():
        centers = record["centers"]
        drops = [single_drop(im, c) for im, c in zip(clean, centers)]
        wet_maps = [detect(im, block)[0] for im, _ in drops]
        canvas = Image.new("RGB", (1148, 919), "#17242c")
        draw = ImageDraw.Draw(canvas)
        name = {"glass": "차창", "tree": "나무"}[site]
        draw.text((12, 5), name + "    노랑 = 상위 941픽셀     청록 = 합성 물방울 경계     흰 사각형 바깥 = 배경 띠", font=font)
        for j, title in enumerate(["왼쪽 입력", "오른쪽 입력", "왼쪽 선택 픽셀", "오른쪽 선택 픽셀"]):
            draw.text((153 + 249*j, 43), title, font=font)
        rows = []
        for i, state in enumerate(prev["states"]):
            y = 77 + 278*i
            eyes = []
            for j, c in enumerate(centers):
                wet = i == j + 1
                im = drops[j][0] if wet else clean[j]
                score = wet_maps[j] if wet else clean_maps[j]
                selected, stats = estimate(score, c)
                truth = drops[j][1] if wet else None
                if wet:
                    stats["inside_drop"] = int((selected & crop(truth, c, 48)).sum())
                eyes.append(stats)
                canvas.paste(panel(im, c), (153 + 249*j, y))
                x = 153 + 249*(2+j)
                canvas.paste(panel(im, c, selected, truth), (x, y))
                draw.text((x, y+242), f"상위 평균 - 띠  {stats['top']:+.4f}", font=font)
            full, top = (eyes[0][k] - eyes[1][k] for k in ("full", "top"))
            assert abs(full - rings["sites"][site][i]["12"]["delta"]) < 1e-8
            assert all(e["count"] == 941 for e in eyes)
            rows.append(dict(state=state, left=eyes[0], right=eyes[1], full=full, top=top))
            draw.text((8, y+58), ["양쪽 깨끗", "왼쪽 물방울", "오른쪽 물방울"][i], font=font)
            draw.text((8, y+95), "왼쪽 - 오른쪽", font=font)
            draw.text((8, y+126), f"{top:+.4f}", font=font)
        canvas.save(out / (site + ".png"))
        results[site] = rows
    report = dict(frame=fid, roi=97, ring_width=12, k=941, sites=results)
    (out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
