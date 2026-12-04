"""Build standard clean-input sheets from saved author SPS disparity outputs."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from sps_pilot import sheet
from sunny_binocular import ROOT,DATA,select_donor
from run_sunny_pair import projection_scale

p=argparse.ArgumentParser()
p.add_argument("--input",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--config",type=Path,required=True)
args=p.parse_args()
cfg=json.loads(args.config.read_text())
records=list(csv.DictReader((args.input/"frames.csv").open()))
frames=list(dict.fromkeys(r["frame"] for r in records))
assert len(frames)==13
for idx,fid in enumerate(frames,1):
    key=f"{idx:02d}" if idx<=12 else "circled"
    folder=args.input/key
    a,b=[np.array(Image.open(DATA/k/(fid+".png"))) for k in ("left","right")]
    v=np.array(Image.open(folder/"right.png"))
    d=np.array(Image.open(folder/(fid+"_left_disparity.png"))).astype(np.float32)/256
    y,x=np.indices(d.shape,dtype=np.float32)
    valid=(d>0)&(d<=x)
    warp=cv2.remap(v,np.where(valid,x-d,-1),y,cv2.INTER_LINEAR)
    out,_=select_donor(a,warp,valid,valid,cfg)
    start=int(np.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20))
    sheet(args.out/(key+".jpg"),[a,b,a,v,warp,out],
          ["Reference left","Reference right","Input left | clean","Input right | clean, down 1.5 px",
           "Author SPS | aligned right","Restored left | team eye-selection rule"],np.s_[:,:1756],start)
