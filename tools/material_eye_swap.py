"""Paired material interventions with frozen local bidirectional refraction decisions."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bidirectional_refraction import align, hypothesis, X, Y
from region_eye_swap import ROOT, DATA, read_png, single_drop, crop

METHODS = ("auto", "eye", "mask")
MATERIALS = ("water", "muddy_water", "opaque_mud")
OUT = ROOT/"logs/runs/sunny-material-eye-swap-dev3-v1"


def render(image, center, material):
    if material == "water":
        return single_drop(image, center)
    # Identical deterministic splat and pigment in the two eye positions.
    local_y, local_x = np.indices((97, 97), dtype=float)-48
    angle = np.arctan2(local_y, local_x)
    radius = 33+4*np.sin(3*angle)+3*np.cos(5*angle+0.4)
    support = np.hypot(local_x,local_y) < radius
    texture = np.random.default_rng(531).normal(0,1,(97,97)).astype(np.float32)
    texture = cv2.GaussianBlur(texture,(0,0),2)
    pigment = np.clip(np.array([88,64,39])+36*texture[...,None],0,255)
    original = crop(image,center,48)
    if material == "muddy_water":
        opacity = np.clip(0.48+0.35*texture,0.28,0.68)[...,None]
        blurred = cv2.GaussianBlur(original,(0,0),3)
        fill = (1-opacity)*blurred+opacity*pigment
    else:
        fill = pigment
    result = image.copy()
    crop(result,center,48)[support] = np.rint(fill[support]).astype("uint8")
    mask = np.zeros(image.shape[:2],bool)
    crop(mask,center,48)[:] = support
    return result,mask


def draw_row(canvas, rownum, images, label):
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",16)
    y = 70+rownum*174
    draw.text((6,y+52),label,font=font,fill="white")
    for i,im in enumerate(images):
        canvas.paste(Image.fromarray(im).resize((160,160),Image.Resampling.NEAREST),(127+165*i,y))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        pool = [r for r in csv.DictReader(f) if r["split"]=="dev" and r["pilot"]=="0"]
    assert len(pool)==75
    records=[]
    for index in (12,37,62):
        row=pool[index]
        fid=row["frame_id"]
        clean=[read_png(DATA/k/(fid+".png"),row[k+"_sha256"],rgb=True) for k in ("left","right")]
        gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(float)/128
        h,w=gt.shape
        left=(round(w*.55),round(h*.64))
        values=crop(gt,left,24)
        assert (values>0).any()
        d=float(np.median(values[values>0]))
        centers=[left,(round(left[0]-d),left[1]-1)]
        canvas=Image.new("RGB",(1120,1120),"#17232b")
        draw=ImageDraw.Draw(canvas)
        font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",17)
        draw.text((8,4),fid+"     복원 기준 시점 = 각 행의 젖은 눈",font=font)
        for j,t in enumerate(("깨끗한 기준","관측 입력","정렬된 반대 눈","자동 선택","정답 눈만","정답 눈 + 경계")):
            draw.text((127+165*j,39),t,font=font)
        clean_canvas=canvas.copy()
        ImageDraw.Draw(clean_canvas).rectangle((0,0,1120,32),fill="#17232b")
        ImageDraw.Draw(clean_canvas).text((8,4),fid+"     복원 기준 시점 = 각 행의 반대쪽 깨끗한 눈 (좌/우 표기는 젖은 눈)",font=font)
        for m,mat in enumerate(MATERIALS):
            for wet in (0,1):
                inputs=clean.copy()
                inputs[wet],truth=render(clean[wet],centers[wet],mat)
                gains=[]
                supports=[]
                donors=[]
                for j,c in enumerate(centers):
                    t,ref,dx=align(inputs[j],inputs[1-j],c,j)
                    stats,_,s=hypothesis(t,ref)
                    gains.append(stats["gain"])
                    supports.append(s)
                    donors.append(cv2.remap(inputs[1-j],X+c[0]-48+dx,Y+c[1]-48+(-1.5 if j==0 else 1.5),cv2.INTER_LINEAR))
                winner=int(np.argmax(gains))
                decision=winner if max(gains)>=1 and abs(gains[0]-gains[1])>=.5 else -1
                metrics={}
                for j,c in enumerate(centers):
                    base=crop(inputs[j],c,48)
                    target=crop(clean[j],c,48)
                    mask=crop(truth,c,48) if j==wet else np.zeros_like(supports[j])
                    applied=(supports[j] & (decision==j),supports[j] & (wet==j),mask)
                    outputs=[np.where(s[...,None],donors[j],base) for s in applied]
                    before=abs(base.astype(int)-target).mean(2)
                    for name,out in zip(METHODS,outputs):
                        after=abs(out.astype(int)-target).mean(2)
                        metrics.setdefault(name,[]).append(dict(inside=int(mask.sum()),outside=int((~mask).sum()),
                            before=float(before[mask].sum()),remaining=float(after[mask].sum()),
                            damage=float(after[~mask].sum()),changed=int(np.count_nonzero(after[~mask]))))
                    if wet!=j:
                        draw_row(clean_canvas,2*m+wet,[target,base,donors[j],*outputs],
                                 ["물방울","흙탕물","진흙"][m]+[" · 좌"," · 우"][wet])
                    if wet==j:
                        draw_row(canvas,2*m+wet,[target,base,donors[j],*outputs],
                                 ["물방울","흙탕물","진흙"][m]+[" · 좌"," · 우"][wet])
                records.append(dict(frame=fid,centers=centers,material=mat,wet=wet,gains=gains,
                                    decision=decision,metrics=metrics))
        canvas.save(OUT/(fid+".png"))
        clean_canvas.save(OUT/(fid+"-clean.png"))
    (OUT/"results.json").write_text(json.dumps(records,indent=2))
    summary={}
    for mat in MATERIALS:
        rows=[r for r in records if r["material"]==mat]
        summary[mat]={}
        for method in METHODS:
            entries=[a for r in rows for a in r["metrics"][method]]
            totals={k:sum(e[k] for e in entries) for k in entries[0]}
            summary[mat][method]=dict(recovery=100*(1-totals["remaining"]/totals["before"]),
                gain=(totals["before"]-totals["remaining"])/totals["inside"],
                damage=totals["damage"]/totals["outside"],changed=100*totals["changed"]/totals["outside"],
                net=(totals["before"]-totals["remaining"]-totals["damage"])/(totals["inside"]+totals["outside"]))
        summary[mat]["decisions"]=[sum(r["decision"]==r["wet"] for r in rows),sum(r["decision"]==-1 for r in rows),sum(r["decision"]==1-r["wet"] for r in rows)]
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    main()

