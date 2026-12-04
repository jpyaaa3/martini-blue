"""Controlled SGBM filter ablations; new estimates are scored separately."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from sunny_binocular import ROOT,DATA,restore
from run_sunny_pair import read_png,projection_scale

CASES=[("baseline",10,60),("no_speckle",10,0),("no_uniqueness",0,60),("both_off",0,0)]
TITLES=["Clean left","Clean right","Baseline","Small-component filter off","Uniqueness filter off","Both filters off"]
REGIONS={"center":np.s_[2:798,256:1500],"tree":np.s_[165:315,995:1350],"road":np.s_[510:585,1030:1345]}


def sheet(path,images,start,box=None):
    tw,th=(640,292) if box is None else (560,round(560*images[0][box].shape[0]/images[0][box].shape[1]))
    canvas=Image.new("RGB",(2*tw,3*(th+32)),"#14232d")
    draw=ImageDraw.Draw(canvas)
    for i,(im,title) in enumerate(zip(images,TITLES)):
        arr=im[:,:1756] if box is None else im[box]
        tile=Image.fromarray(arr).resize((tw,th),Image.Resampling.LANCZOS)
        if box is None and i>=2:
            ImageDraw.Draw(tile).rectangle((round(start*tw/1756),0,tw-1,th-1),outline="red",width=2)
        x,y=i%2*tw,i//2*(th+32)
        draw.text((x+8,y+4),title,font=ImageFont.load_default(size=19),fill="white")
        canvas.paste(tile,(x,y+32))
    canvas.save(path,quality=92)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    manifest=list(csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()))
    pilot=[r for r in manifest if r["split"]=="dev" and r["pilot"]=="1"]
    target=next(csv.DictReader((ROOT/"logs/runs/sunny-vertical-dev75-v1/frames.csv").open()))["frame"]
    extra=next(r for r in manifest if r["frame_id"]==target)
    assert len(pilot)==12 and extra not in pilot
    report=args.out/"report"; report.mkdir(parents=True)
    totals=defaultdict(Counter)
    records=[]
    for idx,r in enumerate(pilot+[extra],1):
        fid=r["frame_id"]
        a,b=[read_png(DATA/side/(fid+".png"),r[side+"_sha256"],rgb=True) for side in ("left","right")]
        v=cv2.warpAffine(b,np.float32([[1,0,0],[0,1,1.5]]),(b.shape[1],b.shape[0]),borderMode=cv2.BORDER_REFLECT_101)
        gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(float)/128
        images=[a,b]
        for name,u,s in CASES:
            _,eye,bg,warp=restore(a,v,dict(cfg,uniqueness=u,speckle=s))
            images.append(warp)
            valid=eye!=3
            if name=="baseline":
                base=valid.copy()
            for region in (["center"] if idx<=12 else ["tree","road"]):
                box=REGIONS[region]
                ok=valid[box]; old=base[box]; known=gt[box]>0
                added=ok & ~old
                measured=ok&known
                sample=added&known
                err=abs(bg[box]-gt[box])
                counts=dict(pixels=ok.size,known=int(known.sum()),missing=int((~ok).sum()),
                            added=int(added.sum()),lost=int((~ok&old).sum()),measured=int(measured.sum()),
                            within2=int((measured&(err<=2)).sum()),sum_error=float(err[measured].sum()),
                            tested_new=int(sample.sum()),good_new=int((sample&(err<=2)).sum()),
                            sum_new_error=float(err[sample].sum()))
                records.append(dict(frame=fid,region=region,case=name,**counts))
                totals[region+"_"+name].update(counts)
        prefix=f"{idx:02d}" if idx<=12 else "circled"
        start=int(np.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20))
        sheet(report/(prefix+".jpg"),images,start)
        if idx==13:
            for region in ["tree","road"]:
                sheet(report/("circled_"+region+".jpg"),images,start,REGIONS[region])
        print(idx,fid,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader(); w.writerows(records)
    (args.out/"summary.json").write_text(json.dumps(totals,indent=2))


if __name__=="__main__":
    main()
