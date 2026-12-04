"""Evaluate the frozen stereo executable on the planned material/coverage grid."""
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
from road_materials import soil
from run_sunny_pair import projection_scale, read_png
from sps_pilot import sheet
from stereo_fusion import DEFAULTS, restore_pair
from sunny_binocular import DATA, ROOT, select_donor
from validate_context import structural_similarity


def score(image, truth, mask):
    delta = (image.astype(np.float32)-truth)/255
    err = np.abs(delta).mean(2)
    mse = float(np.mean(delta*delta))
    return dict(inside=float(err[mask].mean()) if mask.any() else None,
                outside=float(err[~mask].mean()),full=float(err.mean()),
                psnr=-10*math.log10(mse) if mse else None,ssim=structural_similarity(image,truth))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("pilot","test"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8-sig"))
    assert cfg==DEFAULTS
    prov=json.loads((ROOT/"logs/runs/sunny-sps-author12-v1/provenance.json").read_text())
    assert hashlib.sha256(args.binary.read_bytes()).hexdigest()==prov["binary_sha256"]
    manifest=list(csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()))
    rows=[r for r in manifest if (r["split"]=="dev" and r["pilot"]=="1"
          if args.split=="pilot" else r["split"]=="test")]
    assert len(rows)==(12 if args.split=="pilot" else 402)
    controls=json.loads((ROOT/"configs/sunny_surface_v1.json").read_text())
    conditions=[("clean",0,"clear")]+[(m,p,rs) for m in ("water","mud","grime","insect")
                                      for p in (5,15) for rs in ("clear","dirty")]
    destination=args.out
    destination.mkdir(parents=True,exist_ok=True)
    def process(row):
        fid=row["frame_id"]
        clean,right=[read_png(DATA/k/(fid+".png"),row[k+"_sha256"],rgb=True) for k in ("left","right")]
        gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(np.float32)/128
        frame_dir=destination/fid
        frame_dir.mkdir(exist_ok=True)
        yy,xx=np.indices(gt.shape,dtype=np.float32)
        roi=np.s_[:,:1756]
        gt_ok=(gt>0)&(xx>=gt)
        records=[]
        for material,pct,right_condition in conditions:
            key=f"{material}-{pct}-{right_condition}"
            result_path=frame_dir/(key+".json")
            if result_path.exists():
                records.append(json.loads(result_path.read_text()))
                continue
            start=time.perf_counter()
            mask=np.zeros(gt.shape,bool)
            rmask=np.zeros_like(mask)
            a,b=clean,right
            left_seed=right_seed=None
            if material!="clean":
                a,mask,info=soil(clean,fid,material,pct,"L")
                left_seed=info["seed"]
                if right_condition=="dirty":
                    b,rmask,info=soil(right,fid,material,pct,"R")
                    right_seed=info["seed"]
            out,alpha,warp,valid,disp=restore_pair(a,b,args.binary,return_geometry=True)
            old,_=select_donor(a,warp,valid,valid,controls)
            oracle=np.where((mask&valid)[:,:,None],warp,a)
            truth=mask[roi]
            selected=alpha[roi]>0
            known=valid[roi]&(gt[roi]>0)
            measured=[("input",a),("fusion",out),("yamashita",old),("oracle_left_mask",oracle)]
            scores={k:score(im[roi],clean[roi],truth) for k,im in measured}
            shifted=cv2.warpAffine(rmask.astype(np.float32),np.float32([[1,0,0],[0,1,1.5]]),
                                    right.shape[1::-1],borderMode=cv2.BORDER_REFLECT_101)
            dirty_at_gt=cv2.remap(shifted,xx-gt,yy,cv2.INTER_LINEAR)>0
            sample=dict(frame=fid,condition=key,left_seed=left_seed,right_seed=right_seed,
                        mask_pixels=int(truth.sum()),outside_pixels=int((~truth).sum()),
                        right_mask_pixels=int(rmask[roi].sum()),gt_samples=int(known.sum()),
                        disparity_error=float(np.abs(gt[roi]-disp[roi])[known].sum()),
                        detected=int(selected.sum()),hits=int((selected&truth).sum()),
                        union=int((selected|truth).sum()),left_gt_missing=int((mask&(gt<=0))[roi].sum()),
                        left_gt_outside=int((mask&(gt>0)&~gt_ok)[roi].sum()),
                        left_gt_right_dirty=int((mask&gt_ok&dirty_at_gt)[roi].sum()),
                        left_gt_right_clear=int((mask&gt_ok&~dirty_at_gt)[roi].sum()),
                        seconds=time.perf_counter()-start,scores=scores)
            if fid==rows[0]["frame_id"]:
                left_edge=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
                sheet(frame_dir/(key+".jpg"),[clean,right,a,b,warp,out],
                      ["Clean left","Clean right",f"Left | {material} {pct}%",f"Right | {right_condition}",
                       "Aligned right | 20 m overlap","Restored left | 20 m overlap"],roi,left_edge,outline_from=4)
            temp=result_path.with_suffix(".tmp")
            temp.write_text(json.dumps(sample))
            temp.replace(result_path)
            records.append(sample)
        print(fid,len(records),flush=True)
        return records
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        groups=list(pool.map(process,rows))
    samples=[s for group in groups for s in group]
    summary=[]
    for material,pct,rs in conditions:
        key=f"{material}-{pct}-{rs}"
        cond=[s for s in samples if s["condition"]==key]
        assert len({s["frame"] for s in cond})==len(rows)
        for name in ("input","fusion","yamashita","oracle_left_mask"):
            entry=dict(condition=key,method=name,frames=len(cond))
            for metric in ("inside","outside","full","psnr","ssim"):
                values=[s["scores"][name][metric] for s in cond if s["scores"][name][metric] is not None]
                entry[metric]=float(np.mean(values)) if values else None
            entry["whole_improved"]=sum(s["scores"][name]["full"]<s["scores"]["input"]["full"] for s in cond)
            summary.append(entry)
    with (destination/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0]);writer.writeheader();writer.writerows(summary)
    print(len(samples),"completed",flush=True)

if __name__=="__main__":
    main()
