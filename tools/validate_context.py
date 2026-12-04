"""Independent raw-pair validation, fixed Sunny context fusion and Yamashita control."""
import argparse
import csv
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from road_drops import contaminate
from run_sunny_pair import projection_scale, read_png
from sps_pilot import sheet
from stereo_fusion import CONFIG_PATH, DEFAULTS, restore_pair
from sunny_binocular import ROOT,DATA,select_donor


def measure(image,reference,mask):
    difference=(image.astype(np.float32)-reference)/255
    absolute=np.abs(difference).mean(axis=2)
    mse=float((difference**2).mean())
    return dict(inside=float(absolute[mask].mean()),outside=float(absolute[~mask].mean()),
                full=float(absolute.mean()),psnr=-10*math.log10(mse) if mse else None)


def structural_similarity(image, clean):
    a=image.astype(np.float32)/255
    b=clean.astype(np.float32)/255
    def smooth(v):
        return cv2.GaussianBlur(v,(11,11),1.5)[5:-5,5:-5]
    ma,mb=smooth(a),smooth(b)
    va,vb=smooth(a*a)-ma*ma,smooth(b*b)-mb*mb
    cov=smooth(a*b)-ma*mb
    return float(np.mean((2*ma*mb+0.0001)*(2*cov+0.0009)/((ma*ma+mb*mb+0.0001)*(va+vb+0.0009))))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev75","eval"],required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,default=CONFIG_PATH)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if json.loads(args.config.read_text(encoding="utf-8-sig")) != DEFAULTS:
        raise ValueError("Validation requires the frozen inference configuration")
    provenance=json.loads((ROOT/"logs/runs/sunny-sps-author12-v1/provenance.json").read_text())
    assert hashlib.sha256(args.binary.read_bytes()).hexdigest()==provenance["binary_sha256"]
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=list(csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()))
    frames=[r for r in manifest if (r["split"]=="test" if args.split=="eval" else r["split"]=="dev" and r["pilot"]!="1")]
    assert len(frames)==(402 if args.split=="eval" else 75)
    cfg=json.loads((ROOT/"configs/sunny_surface_v1.json").read_text())
    def process(item):
        i,r=item
        fid=r["frame_id"]
        dest=args.out/(fid+".json")
        if dest.exists():
            return json.loads(dest.read_text())
        start=time.perf_counter()
        clean,right=[read_png(DATA/k/(fid+".png"),r[k+"_sha256"],rgb=True) for k in ("left","right")]
        a,mask,sl=contaminate(clean,fid,side="L")
        b,right_mask,sr=contaminate(right,fid,side="R")
        out,alpha,warp,valid,disp=restore_pair(a,b,args.binary,return_geometry=True)
        old,_=select_donor(a,warp,valid,valid,cfg)
        roi=np.s_[:,:1756]
        scores={k:measure(im[roi],clean[roi],mask[roi]) for k,im in [("input",a),("yamashita",old),("fusion",out)]}
        if args.split=="eval":
            gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(np.float32)/128
            known=(gt[roi]>0)&valid[roi]
            yy,xx=np.indices(gt.shape,dtype=np.float32)
            ref_x=xx-gt
            ref_ok=(gt>0)&(ref_x>=0)
            # Ground-truth disparity is evaluated in the rectified image coordinates.
            # Use the same vertical and subpixel sampling path as the actual donor.
            shifted_mask=cv2.warpAffine(right_mask.astype(np.float32),np.float32([[1,0,0],[0,1,1.5]]),
                                        right_mask.shape[1::-1],borderMode=cv2.BORDER_REFLECT_101)
            dirty_at_gt=cv2.remap(shifted_mask,ref_x,yy,cv2.INTER_LINEAR)>0
            scores.update(left_gt_missing=int((mask&(gt<=0))[roi].sum()),
                          left_gt_outside=int((mask&(gt>0)&~ref_ok)[roi].sum()),
                          left_gt_right_dirty=int((mask&ref_ok&dirty_at_gt)[roi].sum()),
                          left_gt_right_clear=int((mask&ref_ok&~dirty_at_gt)[roi].sum()))
            used=alpha[roi]>0
            truth=mask[roi]
            tp=int((used&truth).sum())
            scores.update(disp_samples=int(known.sum()),disp_abs_error=float(np.abs(gt[roi]-disp[roi])[known].sum()),
                          predicted=int(used.sum()),true_positive=tp,union=int((truth|used).sum()))
            oracle=a.copy()
            replace=mask&valid
            oracle[replace]=warp[replace]
            scores["oracle_left_mask"]=measure(oracle[roi],clean[roi],truth)
            for name,image in [("fusion",out),("yamashita",old),("input",a),("oracle_left_mask",oracle)]:
                scores[name]["ssim"]=structural_similarity(image[roi],clean[roi])
        scores.update(frame=fid,seconds=time.perf_counter()-start,left_seed=sl["seed"],right_seed=sr["seed"],
                      mask_count=int(mask[roi].sum()),alpha_mean=float(alpha[roi].mean()))
        if i in (0,len(frames)//2,len(frames)-1):
            x=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
            sheet(args.out/(fid+".jpg"),[clean,right,a,b,warp,out],["Clean left","Clean right","Wet left","Wet right","Aligned right | 20 m overlap","Context fusion | 20 m overlap"],roi,x,outline_from=4)
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(scores))
        tmp.replace(dest)
        print(i+1,fid,flush=True)
        return scores
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(process,enumerate(frames)))
    summary={m:{k:float(np.mean([s[m][k] for s in results])) for k in results[0][m]}
             for m in results[0] if m in ("input","yamashita","fusion","oracle_left_mask")}
    summary.update(frames=len(results),whole_improved=sum(s["fusion"]["full"]<s["input"]["full"] for s in results))
    if args.split=="eval":
        total=lambda key:sum(s[key] for s in results)
        summary.update(disparity_epe=total("disp_abs_error")/total("disp_samples"),
                       disparity_samples=total("disp_samples"),precision=total("true_positive")/total("predicted"),
                       recall=total("true_positive")/total("mask_count"),iou=total("true_positive")/total("union"))
    flat=[]
    for s in results:
        for name in ("input","yamashita","fusion","oracle_left_mask"):
            if name in s:
                flat.append(dict(frame=s["frame"],method=name,**s[name],left_seed=s["left_seed"],right_seed=s["right_seed"],
                                 mask_count=s["mask_count"],seconds=s["seconds"]))
    with (args.out/"frames.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=flat[0]);writer.writeheader();writer.writerows(flat)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
