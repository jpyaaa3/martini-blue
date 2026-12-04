"""Verify pilot outputs, prepare standard sheets, and summarize paired frame counts."""
import csv
import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from road_drops import contaminate
from sps_pilot import sheet
from sunny_binocular import DATA
from run_sunny_pair import projection_scale

src,dest=map(Path,sys.argv[1:])
report=dest/"report"; report.mkdir(exist_ok=True)
rows=list(csv.DictReader((src/"frames.csv").open()))
assert len(rows)==48
paired=[]
for idx in range(1,13):
    line={r["method"]:r for r in rows if int(r["index"])==idx}
    sps=line["sps"]; old=line["previous_shifted"]
    paired.append([float(sps[k])<float(old[k]) for k in ("inside","outside","full_mae")])
    folder=src/f"{idx:02d}"
    def read(n):
        return np.array(Image.open(folder/(n+".png")))
    fid=sps["frame"]
    a,b=[np.array(Image.open(DATA/k/(fid+".png"))) for k in ("left","right")]
    l=read("wet");right=contaminate(b,fid,side="R")[0]
    eye=read("eye_codes");warp=read("aligned_right");out=read("restored")
    assert np.array_equal(out,np.where((eye==2)[...,None],warp,l))
    start=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
    sheet(report/(folder.name+".jpg"),[a,b,l,right,warp,out],
          ["Clean left","Clean right","Contaminated left","Contaminated right | native view",
           "Aligned right | down 1.5 px + SPS","Restored left | binocular selection"],np.s_[:,:1756],start,outline_from=4)
counts=dict(zip(("inside_lower","outside_lower","full_mae_lower"),map(int,np.sum(paired,axis=0))))
(dest/"paired.json").write_text(json.dumps(counts,indent=2))
