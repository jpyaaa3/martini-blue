"""Paired evaluation of the two frozen disparity tolerances on remaining pilot frames."""
import csv
import json

import cv2
import numpy as np
from PIL import Image
from edge_continuity_dev3 import DATA, ROOT, contaminate, detect, read_png


def summarize(table):
    truth, baseline, variant = np.indices(table.shape)
    single = (truth==1) | (truth==2)
    both = truth==0
    categories = {
        "left_correct": ((truth==1)&(baseline==1), (truth==1)&(variant==1)),
        "right_correct": ((truth==2)&(baseline==2), (truth==2)&(variant==2)),
        "correct": (single&(baseline==truth), single&(variant==truth)),
        "wrong": (single&(baseline!=0)&(baseline!=truth), single&(variant!=0)&(variant!=truth)),
        "clean_fp": (both&(baseline!=0), both&(variant!=0)),
    }
    result = {}
    for name,(old,new) in categories.items():
        result[name] = dict(px2=int(table[old].sum()),px6=int(table[new].sum()),
                            added=int(table[new&~old].sum()),lost=int(table[old&~new].sum()))
    return result


def main():
    pilot=[r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open())
           if r["split"]=="dev" and r["pilot"]=="1"]
    previous=ROOT/"logs/runs/sunny-edge-ablation-dev3-v1/results.json"
    excluded=set(json.loads(previous.read_text())["frames"])
    selected=[r for r in pilot if r["frame_id"] not in excluded]
    assert len(pilot)==12 and len(excluded)==3 and len({r["frame_id"] for r in selected})==9
    cache=ROOT/"artifacts/runs/sunny-wet-sps12-v1"
    cache_ids={r["frame"]:int(r["index"]) for r in csv.DictReader((cache/"frames.csv").open())}
    frames={}
    total=np.zeros((4,3,3),np.int64)
    for row in selected:
        fid=row["frame_id"]
        folder=cache/f"{cache_ids[fid]:02d}"
        masks=[]
        images=[]
        for side,key in (("L","left"),("R","right")):
            rgb=read_png(DATA/key/(fid+".png"),row[key+"_sha256"],rgb=True)
            wet,mask,_=contaminate(rgb,fid,side=side)
            images.append(wet)
            masks.append(mask)
        left,right=images
        shifted=cv2.warpAffine(right,np.float32([[1,0,0],[0,1,1.5]]),right.shape[1::-1],borderMode=cv2.BORDER_REFLECT_101)
        assert np.array_equal(left,np.array(Image.open(folder/"wet.png")))
        assert np.array_equal(shifted,np.array(Image.open(folder/"right_shifted.png")))
        raw=np.array(Image.open(folder/"wet_left_disparity.png"))
        assert raw.dtype==np.uint16 and raw.shape==left.shape[:2]
        disp=raw.astype(np.float32)/256
        yy,xx=np.indices(raw.shape,dtype=np.float32)
        valid=(raw>0)&(xx>=disp)
        warp=cv2.remap(shifted,np.where(valid,xx-disp,-1),yy,cv2.INTER_LINEAR)
        assert np.array_equal(warp,np.array(Image.open(folder/"aligned_right.png")))
        predictions=[detect(left,warp,valid,disp,disparity_tol=t)[1] for t in (2,6)]
        gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(np.float32)/128
        eligible=(gt>0)&(xx>=gt)&(xx<1756)&(yy>=1.5)
        right_wet=cv2.remap(masks[1].astype(np.uint8),xx-gt,yy-1.5,cv2.INTER_NEAREST)>0
        truth=masks[0].astype(int)+2*right_wet
        a,b=predictions
        hist=np.bincount((9*truth+3*a+b)[eligible],minlength=36).reshape(4,3,3)
        assert hist.sum()==eligible.sum()
        total+=hist
        frames[fid]=dict(transitions=hist.tolist(),summary=summarize(hist))
        print(fid,flush=True)
    out=ROOT/"logs/runs/sunny-edge-tolerance-dev9-v1"
    out.mkdir(exist_ok=True)
    results=dict(excluded=sorted(excluded),truth=["clean","left wet","right wet","both wet"],
                 predictions=["abstain","left suspect","right suspect"],axes=["truth","2px","6px"],
                 frames=frames,denominators=total.sum(axis=(1,2)).tolist(),total=total.tolist(),summary=summarize(total))
    (out/"results.json").write_text(json.dumps(results,indent=2))
    print(results["denominators"],results["summary"],flush=True)


if __name__=="__main__":
    main()
