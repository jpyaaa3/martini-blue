"""Local two-direction refraction test on the frozen Sunny eye-swap sites."""
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from region_eye_swap import ROOT, DATA, crop, read_png, single_drop

Y, X = np.indices((97, 97), dtype=np.float32)
FIT = ((X.astype(int)//4 + Y.astype(int)//4) % 2 == 0)


def align(target, source, center, side):
    # Source coordinates span the stereo search range; use only surrounding texture.
    x, y = center
    dxs = np.arange(0, 257) * (-1 if side == 0 else 1)
    dy = -1.5 if side == 0 else 1.5
    gy, gx = np.indices((137, 137), dtype=np.float32)
    ring = (np.maximum(abs(gx-68), abs(gy-68)) >= 52)
    target_gray = cv2.cvtColor(crop(target, center, 68), cv2.COLOR_RGB2GRAY).astype(float)
    source_gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    u = gx + x - 68
    v = gy + y - 68 + dy
    costs = []
    for dx in dxs:
        sample = cv2.remap(source_gray, u+float(dx), v, cv2.INTER_LINEAR)
        costs.append(np.minimum(abs(sample[ring]-target_gray[ring]), 35).mean())
    dx = int(dxs[np.argmin(costs)])
    donor = cv2.remap(source_gray, X+x-48+dx, Y+y-48+dy, cv2.INTER_LINEAR).astype(np.float32)
    return target_gray[20:-20,20:-20].astype(np.float32), donor, dx


def hypothesis(target, donor):
    base = abs(target-donor)
    best = 0.
    params = None
    prediction = donor.copy()
    support = np.zeros_like(FIT)
    for cy in range(8, 90, 10):
        for cx in range(8, 90, 10):
            for r in (12, 20, 28, 36, 44):
                box = np.s_[max(0,cy-r):cy+r+1, max(0,cx-r):cx+r+1]
                x, y = X[box], Y[box]
                dist = np.hypot(x-cx, y-cy)
                weight = np.clip((r-dist)/3., 0, 1)
                for scale in (-0.65, -0.25, 0.35, 0.7):
                    sample = cv2.remap(donor, cx+scale*(x-cx), cy+scale*(y-cy), cv2.INTER_LINEAR)
                    pred = donor[box] + weight*(sample-donor[box])
                    gain = base[box] - abs(target[box]-pred)
                    total = float(gain[FIT[box]].sum())
                    if total > best:
                        best = total
                        params = (cx, cy, r, scale)
                        prediction = donor.copy()
                        prediction[box] = pred
                        support[:] = False
                        support[box] = weight > 0
    after = abs(target-prediction)
    return dict(params=params, before=float(base[~FIT].mean()), after=float(after[~FIT].mean()),
                gain=float((base-after)[~FIT].mean())), prediction, support


def main():
    runs = ROOT / "logs/runs"
    prior = json.loads((runs/"sunny-region-eye-swap-v1/results.json").read_text())
    fid = prior["frame"]
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["frame_id"] == fid)
    clean = [read_png(DATA/k/(fid+".png"),row[k+"_sha256"],rgb=True) for k in ("left","right")]
    out = runs/"sunny-bidirectional-refraction-v1"
    out.mkdir(exist_ok=True)
    result = dict(frame=fid, sites={})
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)
    for site, prev in prior["sites"].items():
        centers = prev["centers"]
        wet = [single_drop(im,c) for im,c in zip(clean,centers)]
        canvas = Image.new("RGB",(1000,764),"#14212a")
        draw = ImageDraw.Draw(canvas)
        draw.text((8,6), {"tree":"나무","glass":"차창"}[site]+"    노랑 = 추정 굴절 영역     청록 = 채점용 물방울 경계",font=font)
        for j,t in enumerate(("왼쪽 관측","오른쪽 관측","왼쪽 오염 가설 예측","오른쪽 오염 가설 예측")):
            draw.text((180+202*j,39),t,font=font)
        records = []
        for i,label in enumerate(("양쪽 깨끗","왼쪽 물방울","오른쪽 물방울")):
            inputs = [wet[j][0] if i==j+1 else clean[j] for j in range(2)]
            stats = []
            y0 = 74 + i*228
            for j,c in enumerate(centers):
                target, donor, dx = align(inputs[j],inputs[1-j],c,j)
                rec, pred, support = hypothesis(target,donor)
                rec["dx"] = dx
                stats.append(rec)
                obs = crop(inputs[j],c,48).copy()
                model = np.repeat(np.uint8(np.clip(pred,0,255))[:,:,None],3,axis=2)
                for mask, color, tile in [(support,(255,195,0),model)]:
                    lines,_ = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(tile,lines,-1,color,1)
                if i == j+1:
                    truth = crop(wet[j][1],c,48)
                    rec["iou"] = float((truth & support).sum()/(truth | support).sum())
                    lines,_ = cv2.findContours(truth.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(obs,lines,-1,(0,245,240),1)
                for col,tile in ((j,obs),(j+2,model)):
                    canvas.paste(Image.fromarray(tile).resize((194,194),Image.Resampling.NEAREST),(180+202*col,y0))
                draw.text((180+202*(j+2),y0+195),f"MAE 감소 {rec['gain']:+.2f}",font=font)
            gains = [r["gain"] for r in stats]
            win = int(np.argmax(gains))
            choice = ["왼쪽","오른쪽"][win] if gains[win]>=1 and abs(gains[0]-gains[1])>=0.5 else "보류"
            draw.text((8,y0+58),label,font=font)
            draw.text((8,y0+94),"판정  "+choice,font=font)
            records.append(dict(state=prior["states"][i],left=stats[0],right=stats[1],decision=choice))
        canvas.save(out/(site+".png"))
        result["sites"][site] = records
    (out/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    for site,rs in result["sites"].items():
        for r in rs:
            print(site,r["state"],[(round(r[k]["gain"],3),r[k]["dx"],round(r[k].get("iou",0),3)) for k in ("left","right")],r["decision"])


if __name__=="__main__":
    main()
