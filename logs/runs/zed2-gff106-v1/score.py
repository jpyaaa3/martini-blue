from pathlib import Path
import json, os
import cv2,numpy as np
from zed_four import ROOT,read,cases
import sunny_five_eval as ev
from score_yolo_lines import objects,match,lines
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
cv2.setNumThreads(1)
ev.setup()
rows=[]
last=None
base=ROOT/"artifacts/runs/zed2-gff106-v1/outputs"
dst=ROOT/"logs/runs/zed2-gff106-v1"
dst.mkdir(exist_ok=True)
for s,k,lp,rp,gp in cases("test"):
    if last!=s:
        target=read(gp); gt=np.ascontiguousarray(target[:,:,::-1])
        ref=objects(target,ev.model,ev.demo); _,cm,_=lines(target); n=int(cm.any(0).sum());last=s
    row=dict(scene=s,case=k)
    for tag in ("wet","clean","hint"):
        img=read(base/(s+"_"+k)/(tag+".png"))
        assert img.shape==target.shape
        boxes=objects(img,ev.model,ev.demo); keep=len(match(ref,boxes))
        _,_,wn=lines(img); lost=int((cm & (1-wn)).any(0).sum())
        bgr=np.ascontiguousarray(img[:,:,::-1])
        row[tag]=dict(psnr=float(ev.metrics.calc_psnr(bgr,gt)),ssim=float(ev.metrics.calc_ssim(bgr,gt)),kept=keep,ref=len(ref),new=len(boxes)-keep,lines=(n-lost)/n)
    rows.append(row)
assert len(rows)==len({(v["scene"],v["case"]) for v in rows})==106
summary={}
for tag in ("wet","clean","hint"):
    rr=[v[tag] for v in rows]
    summary[tag]={k:float(np.mean([v[k] for v in rr])) for k in ("psnr","ssim","lines")}
    summary[tag].update({k:sum(v[k] for v in rr) for k in ("kept","ref","new")})
(dst/"records.json").write_text(json.dumps(rows,indent=2))
(dst/"summary.json").write_text(json.dumps(summary,indent=2))
print(summary)
