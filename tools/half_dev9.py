"""Evaluate unconditional equal blending on the frozen flip audit windows."""
import csv
import json
import cv2
import numpy as np
from material_eye_swap import ROOT, DATA, render, align, crop, read_png, X, Y

runs = ROOT/"logs/runs"
old = json.loads((runs/"sunny-refraction-flip-dev9-v1/results.json").read_text())
with (ROOT/"manifests/sunny-v1.csv").open() as f:
    manifest = {r["frame_id"]: r for r in csv.DictReader(f)}
rows = []
for fid in dict.fromkeys(r["frame"] for r in old["records"]):
    meta = manifest[fid]
    clean = [read_png(DATA/k/(fid+".png"), meta[k+"_sha256"], rgb=True) for k in ("left","right")]
    gt = read_png(DATA/"disparity"/(fid+".png"),meta["disparity_sha256"]).astype(float)/128
    h,w = gt.shape
    left = (round(w*.55),round(h*.64))
    ds = crop(gt,left,24)
    centers = [left,(round(left[0]-float(np.median(ds[ds>0]))),left[1]-1)]
    for rec in old["records"]:
        if rec["frame"]!=fid or rec["method"]!="old":
            continue
        wet = rec["wet"]
        inputs = clean.copy()
        if wet>=0:
            inputs[wet],mask = render(clean[wet],centers[wet],rec["material"])
        before = after = damage = 0.
        for j,c in enumerate(centers):
            _,_,dx = align(inputs[j],inputs[1-j],c,j)
            donor = cv2.remap(inputs[1-j],X+c[0]-48+dx,Y+c[1]-48+(-1.5 if j==0 else 1.5),cv2.INTER_LINEAR)
            base = crop(inputs[j],c,48)
            truth = crop(clean[j],c,48)
            inside = crop(mask,c,48) if j==wet else np.zeros(base.shape[:2], bool)
            blended = cv2.addWeighted(base,.5,donor,.5,0)
            err = abs(blended.astype(float)-truth).mean(2)
            before += abs(base.astype(float)-truth)[inside].sum()/3
            after += err[inside].sum()
            damage += err[~inside].sum()
        assert abs(before-rec["before"])<1e-6
        rows.append(dict(frame=fid,material=rec["material"],wet=wet,before=before,after=after,damage=damage,
                         inside=rec["inside"],outside=rec["outside"]))
assert len(rows)==63
summary = []
for mat in dict.fromkeys(r["material"] for r in rows):
    subset = [r for r in rows if r["material"]==mat]
    def total(key):
        return sum(r[key] for r in subset)
    summary.append(dict(material=mat, net=(total("before")-total("after")-total("damage"))/(total("inside")+total("outside")),
                        recovery=1-total("after")/total("before") if total("before") else None, outside=total("damage")/total("outside")))
out = runs/"sunny-half-dev9-v1"
out.mkdir(exist_ok=True)
(out/"results.json").write_text(json.dumps(dict(summary=summary,records=rows),indent=2))
print(summary)
