"""Paired validation of the frozen 1.5 px shift on non-pilot Sunny development pairs."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from run_sunny_pair import read_png, projection_scale
from sunny_binocular import DATA, ROOT, restore


def compare_sheet(path, images, start):
    tw, th, band = 640, 292, 30
    sheet = Image.new("RGB", (2*tw,3*(th+band)), "#17232b")
    labels = ["Clean left", "Clean right", "Aligned right | original", "Aligned right | down 1.5 px",
              "Restored left | original", "Restored left | down 1.5 px"]
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    for i,(img,title) in enumerate(zip(images,labels)):
        tile=Image.fromarray(img[:,:1756]).resize((tw,th),Image.Resampling.LANCZOS)
        if i>=2:
            ImageDraw.Draw(tile).rectangle((round(start*tw/1756),0,tw-1,th-1),outline="red",width=2)
        x,y=i%2*tw,i//2*(th+band)
        draw.text((x+8,y+4),title,font=font,fill="white")
        sheet.paste(tile,(x,y+band))
    sheet.save(path,quality=90)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    roi=np.s_[2:-2,256:1500]
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        frames=[r for r in csv.DictReader(f) if r["split"]=="dev" and r["pilot"]=="0"]
    assert len({r["frame_id"] for r in frames})==len(frames)==75
    report=args.out/"report"
    report.mkdir(parents=True)
    rows=[]
    for i,r in enumerate(frames,1):
        fid=r["frame_id"]
        a,b=[read_png(DATA/side/(fid+".png"),r[side+"_sha256"],rgb=True) for side in ("left","right")]
        shifted=cv2.warpAffine(b,np.float32([[1,0,0],[0,1,1.5]]),(b.shape[1],b.shape[0]),
                               flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        before=restore(a,b,cfg)
        after=restore(a,shifted,cfg)
        gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(float)[roi]/128
        known=gt>0
        common=known & (before[1][roi]!=3) & (after[1][roi]!=3)
        row=dict(index=i,frame=fid,pixels=gt.size,known=int(known.sum()),common=int(common.sum()))
        assert row["common"]>0
        for key,(_,eye,bg,_) in [("before",before),("after",after)]:
            valid=eye[roi]!=3
            error=abs(bg[roi]-gt)
            row[key+"_missing"]=int((~valid).sum())
            row[key+"_within2"]=int((known & valid & (error<=2)).sum())
            row[key+"_common_sum"]=float(error[common].sum())
        rows.append(row)
        start=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
        compare_sheet(report/f"{i:02d}.jpg",[a,b,before[3],after[3],before[0],after[0]],start)
        print(i,fid,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    totals={k:sum(r[k] for r in rows) for k in list(rows[0])[2:]}
    for k in ("before","after"):
        totals[k+"_missing_pct"]=100*totals[k+"_missing"]/totals["pixels"]
        totals[k+"_common_mae"]=totals[k+"_common_sum"]/totals["common"]
        totals[k+"_within2_pct"]=100*totals[k+"_within2"]/totals["known"]
    less_missing=[r["after_missing"]<r["before_missing"] for r in rows]
    less_error=[r["after_common_sum"]<r["before_common_sum"] for r in rows]
    totals.update(frames=len(rows),less_missing=sum(less_missing),less_error=sum(less_error),
                  both=sum(a and b for a,b in zip(less_missing,less_error)))
    (args.out/"summary.json").write_text(json.dumps(totals,indent=2))
    print(json.dumps(totals))


if __name__=="__main__":
    main()
