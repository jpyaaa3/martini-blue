"""Audit the prior experiment and change only its non-abstained target eye."""
import csv
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from material_eye_swap import ROOT, DATA, MATERIALS, render, align, hypothesis, crop, read_png, X, Y
from bidirectional_refraction import FIT

out = ROOT/"logs/runs/sunny-refraction-flip-dev9-v1"
out.mkdir(exist_ok=True)
prior=json.loads((ROOT/"logs/runs/sunny-material-eye-swap-dev3-v1/results.json").read_text())
with (ROOT/"manifests/sunny-v1.csv").open() as f:
    pool=[r for r in csv.DictReader(f) if r["split"]=="dev" and r["pilot"]=="0"]
prior_ids={r["frame"] for r in prior}
eligible=[r for r in pool if r["frame_id"] not in prior_ids]
assert len(eligible)==72
selected=eligible[4::8]
assert len(selected)==9
records=[]
clean_panels=[]
for row in [r for r in pool if r["frame_id"] in prior_ids]+selected:
    fid=row["frame_id"]
    audit=fid in prior_ids
    clean=[read_png(DATA/k/(fid+".png"),row[k+"_sha256"],rgb=True) for k in ("left","right")]
    gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(float)/128
    h,w=gt.shape
    c=(round(w*.55),round(h*.64))
    values=crop(gt,c,24)
    assert (values>0).any()
    centers=[c,(round(c[0]-float(np.median(values[values>0]))),c[1]-1)]
    cases=[(mat,j) for mat in MATERIALS for j in (0,1)]
    for mat,wet in cases if audit else [("clean",-1)]+cases:
        inputs=clean.copy()
        if wet>=0:
            inputs[wet],truth=render(clean[wet],centers[wet],mat)
            assert not np.array_equal(inputs[wet],clean[wet]) and inputs[1-wet] is clean[1-wet]
        gains=[]
        donors=[]
        supports=[]
        for j,c in enumerate(centers):
            t,ref,dx=align(inputs[j],inputs[1-j],c,j)
            st,pred,s=hypothesis(t,ref)
            assert np.array_equal(t,cv2.cvtColor(crop(inputs[j],c,48),cv2.COLOR_RGB2GRAY))
            assert (dx<=0 if j==0 else dx>=0)
            donor=cv2.remap(inputs[1-j],X+c[0]-48+dx,Y+c[1]-48+(-1.5 if j==0 else 1.5),cv2.INTER_LINEAR)
            assert np.max(abs(cv2.cvtColor(donor,cv2.COLOR_RGB2GRAY).astype(float)-ref))<=2
            g=np.mean(np.abs(t[~FIT].astype(float)-ref[~FIT]))-np.mean(np.abs(t[~FIT].astype(float)-pred[~FIT]))
            assert abs(g-st["gain"])<1e-4
            gains.append(st["gain"])
            donors.append(donor)
            supports.append(s)
        choice=int(np.argmax(gains)) if max(gains)>=1 and abs(gains[0]-gains[1])>=.5 else -1
        if audit:
            old=next(r for r in prior if (r["frame"],r["material"],r["wet"])==(fid,mat,wet))
            assert np.allclose(old["gains"],gains) and choice==old["decision"]==1-wet
            continue
        for method,decision in [("old",choice),("flip",1-choice if choice>=0 else -1)]:
            v=dict(frame=fid,material=mat,wet=wet,method=method,choice=decision,gains=gains,
                   before=0.,after=0.,damage=0.,changed=0,outside=0,inside=0)
            panels=[]
            for j,c in enumerate(centers):
                base=crop(inputs[j],c,48)
                target=crop(clean[j],c,48)
                applied=supports[j] & (j==decision)
                result=np.where(applied[...,None],donors[j],base)
                mask=crop(truth,c,48) if j==wet else np.zeros_like(applied)
                err=np.abs(result.astype(float)-target).mean(2)
                v["before"]+=float(np.abs(base.astype(float)-target)[mask].sum()/3)
                v["after"]+=float(err[mask].sum())
                v["damage"]+=float(err[~mask].sum())
                v["changed"]+=int(np.count_nonzero(err[~mask]))
                v["outside"]+=int((~mask).sum())
                v["inside"]+=int(mask.sum())
                if mat=="clean" and method=="flip":
                    panels.extend([base,result])
            if panels:
                clean_panels.append((fid,decision,panels))
            records.append(v)
summary=[]
for mat in ["clean",*MATERIALS]:
    for method in ("old","flip"):
        rs=[r for r in records if r["material"]==mat and r["method"]==method]
        def total(k):
            return sum(r[k] for r in rs)
        summary.append(dict(material=mat,method=method,correct=sum(r["choice"]==r["wet"] and r["wet"]>=0 for r in rs),
            abstain=sum(r["choice"]<0 for r in rs),n=len(rs),recovery=100*(1-total("after")/total("before")) if total("before") else None,
            clean_mae=total("damage")/total("outside"),clean_changed_pct=100*total("changed")/total("outside"),
            net=(total("before")-total("after")-total("damage"))/(total("inside")+total("outside"))))
(out/"results.json").write_text(json.dumps(dict(audited_previous=len(prior),selection="eligible[4::8]",summary=summary,records=records),indent=2))
canvas=Image.new("RGB",(670,9*108+27),"#18232a")
draw=ImageDraw.Draw(canvas)
for i,s in enumerate(("left clean","left flipped","right clean","right flipped")):
    draw.text((195+i*112,4),s)
for i,(fid,j,panels) in enumerate(clean_panels):
    y=25+i*108
    draw.text((7,y+28),fid.split("_")[1][-12:])
    draw.text((7,y+50),"abstain" if j<0 else "modified "+["left","right"][j])
    for col,a in enumerate(panels):
        canvas.paste(Image.fromarray(a),(195+112*col,y))
canvas.save(out/"clean.png")
print(json.dumps(summary))
