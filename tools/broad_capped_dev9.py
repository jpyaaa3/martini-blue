"""Broad blending diagnostic on the first dev9 frame (selection independent of outcomes)."""
import csv
import json
import cv2
import numpy as np
from PIL import Image
import math
from sps_pilot import sheet
from run_sunny_pair import projection_scale
from edge_continuity_dev3 import DATA,ROOT,contaminate,read_png
from stereo_fusion import fuse


def evaluate(fid, previous, out):
    runs=ROOT/"logs/runs"
    row=next(r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["frame_id"]==fid)
    cache=ROOT/"artifacts/runs/sunny-wet-sps12-v1"
    idx=next(int(r["index"]) for r in csv.DictReader((cache/"frames.csv").open()) if r["frame"]==fid)
    folder=cache/f"{idx:02d}"
    clean=[]; wet=[]; masks=[]
    for key,side in (("left","L"),("right","R")):
        im=read_png(DATA/key/(fid+".png"),row[key+"_sha256"],rgb=True)
        img,mask,_=contaminate(im,fid,side=side)
        clean.append(im); wet.append(img); masks.append(mask)
    raw=np.array(Image.open(folder/"wet_left_disparity.png"))
    yy,xx=np.indices(raw.shape,dtype=np.float32)
    d=raw.astype(np.float32)/256
    valid=(raw>0)&(xx>=d)
    shifted=cv2.warpAffine(wet[1],np.float32([[1,0,0],[0,1,1.5]]),raw.shape[::-1],borderMode=cv2.BORDER_REFLECT_101)
    warp=cv2.remap(shifted,np.where(valid,xx-d,-1),yy,cv2.INTER_LINEAR)
    assert np.array_equal(wet[0],np.array(Image.open(folder/"wet.png")))
    assert np.array_equal(warp,np.array(Image.open(folder/"aligned_right.png")))
    current, favor_right=fuse(wet[0],warp,valid)
    _, favor_left=fuse(warp,wet[0],valid)
    left=wet[0].astype(np.float32)
    offset=np.median((left-warp)[valid],axis=0)
    right=np.clip(warp.astype(np.float32)+offset,0,255)
    def mix(weight):
        return np.rint(left+weight[:,:,None]*(right-left)).astype(np.uint8)
    weight=valid*(0.5+0.5*(favor_right-favor_left))
    images=dict(input=wet[0],current=current,half=mix(valid*0.5),weighted=mix(weight))

    # The extra correction is limited to two 8-bit levels in any channel.
    # Keep the established correction where the original method already trusts the right.
    max_diff=np.max(np.abs(right-left),axis=2)
    extra=np.minimum(0.5,2/np.maximum(max_diff,1))*(1-favor_left)
    capped=valid*(favor_right+(1-favor_right)*extra)
    images["capped"]=mix(capped)
    gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(np.float32)/128
    eligible=(gt>0)&(xx>=gt)&(xx<1756)&(yy>=1.5)
    truth=masks[0].astype(int)+2*(cv2.remap(masks[1].astype(np.uint8),xx-gt,yy-1.5,cv2.INTER_NEAREST)>0)
    groups={}
    for name,group in [(k,eligible&(truth==j)) for j,k in enumerate(("clean","left_wet","right_wet","both_wet"))]+[("scored",eligible),("whole",xx<1756)]:
        groups[name]=dict(n=int(group.sum()),avg_right_broad=float(weight[group].mean()),avg_right_capped=float(capped[group].mean()),mae={
            method:float(np.abs(im[group].astype(float)-clean[0][group]).mean()) for method,im in images.items()})
    if fid==sorted(previous["frames"])[0]:
        base=json.loads((runs/"sunny-broad-blend-one-v1/results.json").read_text())
        for group in groups:
            for method,mae in base["groups"][group]["mae"].items():
                assert abs(groups[group]["mae"][method]-mae)<1e-5
        overlap=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
        sheet(out/"example.jpg",[*clean,*wet,warp,images["capped"]],
              ["Clean left","Clean right","Wet left","Wet right","Aligned right","Restored left | capped extra correction"],
              np.s_[:,:1756],overlap,outline_from=4)
    return groups


def main():
    runs=ROOT/"logs/runs"
    previous=json.loads((runs/"sunny-edge-tolerance-dev9-v1/results.json").read_text())
    out=runs/"sunny-broad-capped-dev9-v1"
    out.mkdir(exist_ok=True)
    frames={}
    for fid in sorted(previous["frames"]):
        frames[fid]=evaluate(fid,previous,out)
        print(fid,flush=True)
    assert len(frames)==9
    means={}
    for group in next(iter(frames.values())):
        n=sum(row[group]["n"] for row in frames.values())
        means[group]={name:sum(row[group]["mae"][name]*row[group]["n"] for row in frames.values())/n
                      for name in ("input","current","half","weighted","capped")}
    (out/"results.json").write_text(json.dumps(dict(means=means,frames=frames),indent=2))
    print(means)


if __name__=="__main__":
    main()
