"""Post-hoc trace, keeping the donor coordinates and decisions of sunny-wet-sps12-v1."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from road_drops import contaminate
from sunny_binocular import ROOT, DATA, select_donor

SOURCE = ROOT / "artifacts/runs/sunny-wet-sps12-v1"
DEST = ROOT / "logs/runs/sunny-wet-choice12-v1"
CFG = json.loads((ROOT / "configs/sunny_surface_v1.json").read_text())


def shifted(image):
    return cv2.warpAffine(image, np.float32([[1, 0, 0], [0, 1, 1.5]]),
                          image.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)


def error(image, clean):
    return np.abs(image.astype(np.int16) - clean).sum(axis=2)


def sheet(path, panels, width):
    height = round(width * panels[0][1].shape[0] / panels[0][1].shape[1])
    canvas = Image.new("RGB", (2 * width, 3 * (height + 30)), "#17232b")
    draw = ImageDraw.Draw(canvas)
    for i, (title, img) in enumerate(panels):
        x, y = i % 2 * width, i // 2 * (height + 30)
        draw.text((x+6, y+4), title, font=ImageFont.load_default(size=16), fill="white")
        canvas.paste(Image.fromarray(img).resize((width, height)), (x, y+30))
    canvas.save(path, quality=94, subsampling=0)


def audit():
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = csv.DictReader((ROOT / "manifests/sunny-v1.csv").open())
    frames = [r["frame_id"] for r in manifest if r["pilot"] == "1" and r["split"] == "dev"]
    assert len(frames) == 12
    sums = Counter()
    for i, fid in enumerate(frames, 1):
        folder = SOURCE / f"{i:02}"
        def load(name):
            return np.array(Image.open(folder / (name + ".png")))
        left, warp, disp = load("wet"), load("aligned_right"), load("wet_left_disparity")
        y, x = np.indices(disp.shape, dtype=np.float32)
        xr = x - disp.astype(np.float32)/256
        valid = (disp > 0) & (xr >= 0)
        def align(img):
            return cv2.remap(shifted(img), np.where(valid, xr, -1), y, cv2.INTER_LINEAR)
        trace = {"regions": {}}
        out, eye = select_donor(left, warp, valid, valid, CFG, trace=trace)
        assert np.array_equal(out, load("restored")) and np.array_equal(eye, load("eye_codes"))
        clean, native = [np.array(Image.open(DATA / k / (fid+".png"))) for k in ("left", "right")]
        wet_l, ml, _ = contaminate(clean, fid, side="L")
        wet_r, mr, _ = contaminate(native, fid, side="R")
        assert np.array_equal(wet_l, left) and np.array_equal(align(wet_r), warp)
        clean_donor = align(native)
        rd = align(mr.astype(np.float32)) > 0
        roi = x < 1756
        better = error(out, clean) < error(left, clean)
        success = roi & ml & ~rd & (eye == 2) & better
        copied = roi & ~ml & rd & (eye == 2) & np.any(warp != clean_donor, axis=2)
        harm = copied & (error(out, clean) > error(clean_donor, clean))
        sums.update(improved=int((roi & ml & better).sum()), damaged=int((roi & ~ml & (error(out,clean)>0)).sum()))
        labels = trace["labels"]
        def counts(mask):
            return np.bincount(labels[mask], minlength=labels.max()+1)
        data = {k:counts(v) for k,v in dict(success=success, copied=copied, harm=harm,
                    left_only=roi & ml & ~rd, right_only=roi & ~ml & rd).items()}
        for k, region in trace["regions"].items():
            rows.append(dict(frame=i, label=k, offset=trace["offset"], **region,
                             **{name:int(n[k]) for name,n in data.items()}))
        overlay = left.copy()
        overlay[success] = (0, 225, 159)
        overlay[copied] = (255, 165, 0)
        overlay[harm] = (246, 32, 161)
        colors = {"edge":(77,172,255), "texture":(255,197,52),
                  "bright":(235,94,100), "dark":(145,101,235)}
        lut = np.zeros((labels.max()+1, 3), np.uint8)
        for k, region in trace["regions"].items():
            if region["right"]:
                lut[k] = colors[region["branch"]]
        branches = left.copy()
        branches[eye==2] = lut[labels[eye==2]]
        sheet(DEST/f"{i:02}.jpg", [
            ("Wet left", left), ("Wet right aligned | frozen SPS", warp),
            ("Clean left reference", clean), ("Restored left", out),
            ("Green: removal | pink: added error | amber: other transfer", overlay),
            ("Right picks | blue: edge, gold: texture, red: bright, violet: dark", branches)], 610)
        if i == 1:
            # Exactly the previous report's peak clean-damage crop.
            score = error(out,clean)*(~ml)
            _, u, v = max((score[b:b+128,a:a+256].sum(),a,b)
                        for b in range(0,673,32) for a in range(0,1501,32))
            box = np.s_[v:v+128,u:u+256]
            sky = np.bincount(labels[box][harm[box]], minlength=len(lut))
            if not sky.any():
                raise ValueError("No confirmed transfers worsening error in prior crop")
            k = int(sky.argmax())
            marked = overlay.copy()
            outline = (labels==k).astype(np.uint8)
            marked[cv2.morphologyEx(outline,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))!=0]=(45,180,255)
            sheet(DEST/"sky.jpg", [(title,img[box]) for title,img in [
                ("Wet left",left),("Wet right at same SPS coordinates",warp),
                ("Clean left reference",clean),("Restored left",out),
                ("Clean right at same SPS coordinates",clean_donor),
                ("Blue outline: traced region | pink: added error",marked)]],410)
            sky_info = dict(x=int(u), y=int(v), label=k, offset=trace["offset"],
                crop_harm=int(sky.sum()), component_harm_in_crop=int(sky[k]), **trace["regions"][k])
    assert sums["improved"]==280749 and sums["damaged"]==353480
    with (DEST/"regions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    stats={}
    for branch in ("edge","texture","bright","dark"):
        group=[r for r in rows if r["branch"]==branch]
        stats[branch]={name:sum(r[name] for r in group) for name in data}
        for name in ("left_only","right_only"):
            stats[branch][name+"_picked"]=sum(r[name] for r in group if r["right"])
    result=dict(branches=stats,sky=sky_info,prior_counts=sums)
    (DEST/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    audit()
