"""Wet SPS vs wet SGBM on frozen Sunny pilot inputs, equal vertical correction."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from road_drops import contaminate
from run_sunny_pair import projection_scale, read_png, ssim
from sps_pilot import linux, sheet
from sunny_binocular import DATA, ROOT, restore, select_donor


def infer_sps(left, shifted, folder, binary, cfg):
    for filename, image in [("wet.png",left),("right_shifted.png",shifted)]:
        Image.fromarray(image).save(folder/filename)
    subprocess.run(["wsl","-d","Ubuntu-22.04","--cd",linux(folder),"--",linux(binary),
                    "wet.png","right_shifted.png"],check=True)
    raw=cv2.imread(str(folder/"wet_left_disparity.png"),cv2.IMREAD_UNCHANGED)
    assert raw.shape==left.shape[:2] and raw.dtype==np.uint16
    disparity=raw.astype(np.float32)/256
    y,x=np.indices(raw.shape,dtype=np.float32)
    valid=(raw>0)&(disparity<=x)
    warp=cv2.remap(shifted,np.where(valid,x-disparity,-1),y,cv2.INTER_LINEAR)
    out,eye=select_donor(left,warp,valid,valid,cfg)
    assert np.array_equal(out,np.where((eye==2)[...,None],warp,left))
    return out,warp,eye


def main():
    p=argparse.ArgumentParser()
    for key in ("config","out","binary"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    provenance=json.loads((ROOT/"logs/runs/sunny-sps-author12-v1/provenance.json").read_text())
    assert hashlib.sha256(args.binary.read_bytes()).hexdigest()==provenance["binary_sha256"]
    prior=ROOT/"artifacts/runs/sunny-surface12-20261204"
    pilot=[r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["pilot"]=="1" and r["split"]=="dev"]
    frozen=list(csv.DictReader((prior/"frames.csv").open()))
    assert len(pilot)==len(frozen)==12
    report=args.out/"report"; report.mkdir(parents=True)
    comparison=args.out/"comparison"; comparison.mkdir()
    rows=[]
    crop=np.s_[:,:1756]
    for idx,(r,ref) in enumerate(zip(pilot,frozen),1):
        fid=r["frame_id"]; assert fid==ref["frame_id"]
        tag=f"{idx:02d}"; folder=args.out/tag; folder.mkdir()
        a,b=[read_png(DATA/k/(fid+".png"),r[k+"_sha256"],rgb=True) for k in ("left","right")]
        left,mask,ls=contaminate(a,fid,side="L")
        right,_,rs=contaminate(b,fid,side="R")
        for side,img in [("left",left),("right",right)]:
            assert np.array_equal(img[crop],np.array(Image.open(prior/tag/(side+".png"))))
        shifted=cv2.warpAffine(right,np.float32([[1,0,0],[0,1,1.5]]),right.shape[1::-1],
                               flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        t=time.perf_counter()
        base,_,_,_=restore(left,shifted,cfg)
        out,warp,eye=infer_sps(left,shifted,folder,args.binary,cfg)
        runtime=time.perf_counter()-t
        for filename,img in [("restored",out),("previous_shifted",base),("aligned_right",warp),("eye_codes",eye)]:
            Image.fromarray(img).save(folder/(filename+".png"))
        # Only now score masks and reference RGB; all methods share exactly the same ROI.
        m=mask[crop]; clean=a[crop].astype(np.float32)/255
        left_roi=left[crop]
        legacy=np.array(Image.open(prior/tag/"restored.png"))
        errors={}
        for name,img in [("input",left_roi),("previous_unshifted",legacy),("previous_shifted",base[crop]),("sps",out[crop])]:
            value=img.astype(np.float32)/255
            err=np.abs(img.astype(np.int16)-a[crop]).sum(2)
            errors[name]=err
            changed= np.any(img!=left_roi,axis=2)
            rows.append(dict(index=idx,frame=fid,method=name,left_seed=ls["seed"],right_seed=rs["seed"],
                     inside_pixels=int(m.sum()),outside_pixels=int((~m).sum()),
                     inside=float(err[m].mean()/765),outside=float(err[~m].mean()/765),
                     improved_inside=int((m&(err<errors["input"])).sum()),
                     worsened_inside=int((m&(err>errors["input"])).sum()),
                     changed_outside=int((~m&changed).sum()),full_mae=float(err.mean()/765),
                     psnr=float(-10*np.log10(np.mean((clean-value)**2))),ssim=ssim(value,clean),
                     pair_inference_seconds=runtime))
        start=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
        sheet(report/(tag+".jpg"),[a,b,left,right,warp,out],
              ["Clean left","Clean right","Contaminated left","Contaminated right | native view",
               "Aligned right | down 1.5 px + SPS","Restored left | binocular selection"],crop,start,outline_from=4)
        overlays=[]
        for name in ("previous_shifted","sps"):
            err=errors[name]; source=errors["input"]
            overlay=left_roi.copy()
            for target,color in [(m&(err<source),(0,237,178)),(m&(err>source),(251,166,1)),(~m&(err>0),(242,34,173))]:
                overlay[target]=.22*left_roi[target]+.78*np.array(color)
            overlays.append(overlay)
        sheet(comparison/(tag+".jpg"),[a,left,base,out,*overlays],
              ["Clean left","Contaminated left","Restored | previous, down 1.5 px","Restored | SPS, down 1.5 px",
               "Previous | green: improved, orange: worse, pink: outside damage","SPS | same scoring colors"],crop,start)
        print(idx,fid,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={}
    for name in ["input","previous_unshifted","previous_shifted","sps"]:
        group=[r for r in rows if r["method"]==name]
        summary[name]={k:float(np.mean([r[k] for r in group])) for k in ["inside","outside","full_mae","psnr","ssim"]}
        summary[name].update({k:sum(r[k] for r in group) for k in ["improved_inside","worsened_inside","changed_outside","inside_pixels","outside_pixels"]})
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
