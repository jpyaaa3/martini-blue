"""Show the released disparity samples among newly filled pixels in the marked crops."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from ablate_filters import CASES,REGIONS
from sunny_binocular import ROOT,DATA,restore
from run_sunny_pair import read_png

p=argparse.ArgumentParser()
p.add_argument("--config",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
args=p.parse_args()
fid=next(csv.DictReader((ROOT/"logs/runs/sunny-vertical-dev75-v1/frames.csv").open()))["frame"]
r=next(r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["frame_id"]==fid)
a,b=[read_png(DATA/k/(fid+".png"),r[k+"_sha256"],rgb=True) for k in ("left","right")]
v=cv2.warpAffine(b,np.float32([[1,0,0],[0,1,1.5]]),(b.shape[1],b.shape[0]),borderMode=cv2.BORDER_REFLECT_101)
gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(float)/128
cfg=json.loads(args.config.read_text())
sheet=Image.new("RGB",(1040,790),"#17232b");draw=ImageDraw.Draw(sheet)
font=ImageFont.load_default(size=18)
draw.text((8,8),"New donors with ground truth   |   green: error <= 2 px     magenta: error > 2 px",font=font,fill="white")
for i,(name,u,s) in enumerate(CASES):
    _,eye,bg,warp=restore(a,v,dict(cfg,uniqueness=u,speckle=s))
    if i==0:
        holes=eye==3
        continue
    for j,k in enumerate(["tree","road"]):
        box=REGIONS[k]
        tested=(holes&(eye!=3)&(gt>0))[box]
        err=abs(bg[box]-gt[box])
        im=Image.fromarray(warp[box]).resize((520,round(520*tested.shape[0]/tested.shape[1])),Image.Resampling.LANCZOS)
        marks=ImageDraw.Draw(im)
        for y,x in zip(*np.nonzero(tested)):
            cx,cy=round(x*im.width/tested.shape[1]),round(y*im.height/tested.shape[0])
            marks.rectangle((cx,cy,cx+1,cy+1),fill=(28,255,97) if err[y,x]<=2 else (255,30,182))
        top=40+(i-1)*248
        draw.text((j*520+8,top),f"{k} | {name} | GT samples {tested.sum()}",font=font,fill="white")
        sheet.paste(im,(j*520,top+25))
sheet.save(args.out/"new_donor_checks.jpg",quality=96,subsampling=0)
