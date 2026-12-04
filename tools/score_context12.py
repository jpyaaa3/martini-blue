"""Score frozen SPS pilot frames with the two-view context rule."""
import csv
import json
import math
import numpy as np
from PIL import Image
from sunny_binocular import ROOT,DATA
from road_drops import contaminate
from sps_pilot import sheet
from run_sunny_pair import projection_scale
from stereo_fusion import fuse

def main():
    src=ROOT/"artifacts/runs/sunny-wet-sps12-v1"
    dst=ROOT/"logs/runs/sunny-context12-v1"
    dst.mkdir(parents=True,exist_ok=True)
    frames=[r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["pilot"]=="1" and r["split"]=="dev"]
    rows=[]
    for i,r in enumerate(frames,1):
        folder=src/f"{i:02}"
        def read(name):
            return np.array(Image.open(folder/(name+".png")))
        fid=r["frame_id"]
        wet,warp,raw=map(read,["wet","aligned_right","wet_left_disparity"])
        valid=(raw>0)&(raw.astype(np.float32)/256<=np.arange(raw.shape[1]))
        out,alpha=fuse(wet,warp,valid)
        clean,right=[np.array(Image.open(DATA/k/(fid+".png"))) for k in ("left","right")]
        check,mask,_=contaminate(clean,fid,side="L")
        dirty_r,_,_=contaminate(right,fid,side="R")
        assert np.array_equal(wet,check) and np.array_equal(out[~valid],wet[~valid])
        roi=np.s_[:,:1756]
        for name,img in (("input",wet),("yamashita",read("restored")),("fusion",out)):
            err=np.abs(img.astype(np.int16)-clean).mean(2)[roi]/255
            rows.append(dict(frame=fid,method=name,inside=err[mask[roi]].mean(),outside=err[~mask[roi]].mean(),full=err.mean()))
        start=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
        sheet(dst/f"{i:02}.jpg",[clean,right,wet,dirty_r,warp,out],["Clean left","Clean right","Wet left","Wet right","Aligned right | 20 m overlap","Context fusion | 20 m overlap"],roi,start,outline_from=4)
    with (dst/"frames.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary={m:{k:np.mean([r[k] for r in rows if r["method"]==m]) for k in ("inside","outside","full")} for m in ("input","yamashita","fusion")}
    (dst/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=="__main__":
    main()
