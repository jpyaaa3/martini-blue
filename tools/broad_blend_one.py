"""Broad blending diagnostic on the first dev9 frame (selection independent of outcomes)."""
import csv
import json
import cv2
import numpy as np
from PIL import Image
from edge_continuity_dev3 import DATA,ROOT,contaminate,read_png
from stereo_fusion import fuse


def main():
    runs=ROOT/"logs/runs"
    previous=json.loads((runs/"sunny-edge-tolerance-dev9-v1/results.json").read_text())
    fid=sorted(previous["frames"])[0]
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
    gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(np.float32)/128
    eligible=(gt>0)&(xx>=gt)&(xx<1756)&(yy>=1.5)
    truth=masks[0].astype(int)+2*(cv2.remap(masks[1].astype(np.uint8),xx-gt,yy-1.5,cv2.INTER_NEAREST)>0)
    groups={}
    for name,group in [(k,eligible&(truth==j)) for j,k in enumerate(("clean","left_wet","right_wet","both_wet"))]+[("scored",eligible),("whole",xx<1756)]:
        groups[name]=dict(n=int(group.sum()),avg_right=float(weight[group].mean()),mae={
            method:float(np.abs(im[group].astype(float)-clean[0][group]).mean()) for method,im in images.items()})
    out=runs/"sunny-broad-blend-one-v1"
    out.mkdir(exist_ok=True)
    payload=dict(frame=fid,valid_fraction=float(valid[:,:1756].mean()),groups=groups)
    if (out/"results.json").exists():
        assert payload == json.loads((out/"results.json").read_text())
    from render_broad_weights import render
    render(out,fid,DATA,clean,wet,warp,images["weighted"],weight,valid,eligible,truth)
    (out/"results.json").write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload))


if __name__=="__main__":
    main()
