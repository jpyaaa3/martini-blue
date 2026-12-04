"""Directional control: move the right image down or up by 1.5 pixels."""
import argparse
import csv
import json

import cv2
import numpy as np
from pathlib import Path
from sunny_binocular import DATA,ROOT,restore
from run_sunny_pair import read_png

p=argparse.ArgumentParser()
p.add_argument("--config",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
args=p.parse_args()
cfg=json.loads(args.config.read_text())
rows=[]
for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()):
    if r["split"]!="dev" or r["pilot"]!="1":
        continue
    fid=r["frame_id"]
    a,b=[read_png(DATA/side/(fid+".png"),r[side+"_sha256"],rgb=True) for side in ("left","right")]
    gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(float)/128
    crop=np.s_[2:-2,256:1500]
    for shift in (0,1.5,-1.5):
        shifted=b if shift==0 else cv2.warpAffine(b,np.float32([[1,0,0],[0,1,shift]]),
                     (b.shape[1],b.shape[0]),borderMode=cv2.BORDER_REFLECT_101)
        _,eye,bg,_=restore(a,shifted,cfg)
        valid=eye[crop]!=3
        known=gt[crop]>0
        measured=known&valid
        err=abs(bg[crop][measured]-gt[crop][measured])
        rows.append(dict(frame=fid,shift_down=shift,pixels=valid.size,missing=int((~valid).sum()),
                         known=int(known.sum()),measured=int(measured.sum()),within2=int((err<=2).sum()),
                         summed_epe=float(err.sum())))
with (args.out/"frames.csv").open("w",newline="") as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
summary={str(v):{k:sum(r[k] for r in rows if r["shift_down"]==v) for k in list(rows[0])[2:]} for v in (0,1.5,-1.5)}
(args.out/"summary.json").write_text(json.dumps(summary,indent=2))
