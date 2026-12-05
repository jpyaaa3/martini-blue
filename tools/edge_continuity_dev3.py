"""Single stereo pair: diagnostic of signed edge continuity, in left coordinates."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from road_drops import contaminate
from run_sunny_pair import read_png
from stereo_fusion import restore_pair
from sunny_binocular import ROOT, DATA


def shift(a, x, y):
    return cv2.warpAffine(a, np.float32([[1,0,x],[0,1,y]]), a.shape[::-1],
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)


def gradients(rgb):
    gray=cv2.GaussianBlur(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(5,5),1)
    return [cv2.Sobel(gray,cv2.CV_32F,*orders,ksize=3,scale=1/8)
            for orders in ((1,0),(0,1))]


def detect(left,right,valid,disp,*,candidate_diff=15,anchor_diff=10,anchor_strength=6,
           disparity_tol=2,one_endpoint=False,erosion=5):
    # All arrays share left coordinates. 'right' is the SPS-aligned right RGB.
    left_f=left.astype(np.float32)
    right_f=right.astype(np.float32)
    right_f+=np.median((left_f-right_f)[valid],axis=0)
    diff=np.mean(np.abs(left_f-right_f),axis=2)
    trusted=cv2.erode(valid.astype(np.uint8),np.ones((erosion,erosion),np.uint8)).astype(bool)
    candidate=trusted & (diff>=candidate_diff)
    gradients_lr=[gradients(im) for im in (left,right)]
    scores=np.zeros((2,*disp.shape),np.float32)
    window=np.ones((3,3),np.uint8)
    for angle in np.arange(0,np.pi,np.pi/12):
        tx,ty=np.cos(angle),np.sin(angle)
        projected=[-ty*gx+tx*gy for gx,gy in gradients_lr]
        for sign in (-1,1):
            # Allow one pixel localization error while preserving polarity.
            edges=[cv2.dilate(np.maximum(sign*g,0),window) for g in projected]
            common=np.minimum(*edges)
            anchor=np.where(trusted & (diff<anchor_diff) & (common>=anchor_strength),common,0)
            ends=[np.zeros_like(common),np.zeros_like(common)]
            for k,direction in enumerate((-1,1)):
                for radius in (6,12,24,40):
                    x=round(direction*radius*tx)
                    y=round(direction*radius*ty)
                    neighbor=shift(anchor,x,y)
                    consistent=np.abs(shift(disp,x,y)-disp)<=disparity_tol
                    np.maximum(ends[k],neighbor*consistent,out=ends[k])
            bridge=np.maximum(*ends) if one_endpoint else np.minimum(*ends)
            for dirty in (0,1):
                good=edges[1-dirty]
                bad=edges[dirty]
                # Cap by weaker endpoint, require the opposite eye to continue the edge.
                evidence=np.maximum(np.minimum(bridge,good)-bad,0)
                np.maximum(scores[dirty],evidence,out=scores[dirty])
    scores*=candidate
    # Vote for only one eye when its evidence exceeds its competitor by 5 intensity units.
    delta=scores[0]-scores[1]
    decision=np.where(delta>=5,1,np.where(delta<=-5,2,0)).astype(np.uint8)
    return scores,decision


def draw(path,images,masks,scores,dec,disp,valid):
    yy,xx=np.indices(dec.shape)
    xr=np.rint(xx-disp).astype(int)
    yr=np.rint(yy-1.5).astype(int)
    usable=valid & (yr>=0) & (xr>=0) & (xr<dec.shape[1])
    right=np.zeros(dec.shape,np.float32)
    np.maximum.at(right,(yr[usable],xr[usable]),scores[1][usable])
    font=ImageFont.load_default(size=18)
    sheet=Image.new("RGB",(1380,2*244),"#18232c")
    d=ImageDraw.Draw(sheet)
    for j,score in enumerate((scores[0],right)):
        for c,(img,title) in enumerate(((images[j],"Wet input"),(np.clip(score/25,0,1)*255,"Edge break evidence"),(masks[j]*255,"Ground truth"))):
            tile=Image.fromarray(img.astype(np.uint8)).convert("RGB")
            sheet.paste(tile.resize((460,209),Image.Resampling.LANCZOS),(c*460,j*244+31))
            d.text((c*460+6,j*244+3),["Left","Right"][j]+" | "+title,font=font)
    sheet.save(path)


def main():
    folder=ROOT/"logs/runs/sunny-edge-continuity-dev3-v1"
    folder.mkdir(parents=True,exist_ok=True)
    prior=json.loads((ROOT/"logs/runs/sunny-atelili-dev3-v1/results.json").read_text())
    frames=[r["frame"] for r in prior["records"]]
    ab_folder=ROOT/"logs/runs/sunny-context-water-test402-v4/report/comparison-094100"
    ab=json.loads((ab_folder/"regions.json").read_text())
    manifest={r["frame_id"]:r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open())}
    result={}
    total=np.zeros((4,3),int)
    for i,fid in enumerate(frames+[ab["frame"]]):
        row=manifest[fid]
        images,masks=[],[]
        for key,side in (("left","L"),("right","R")):
            im=read_png(DATA/key/(fid+".png"),row[key+"_sha256"],rgb=True)
            wet,mask,_=contaminate(im,fid,side=side)
            images.append(wet)
            masks.append(mask)
        _,_,warp,valid,disp=restore_pair(*images,ROOT/"artifacts/upstream/sps-2702e4d4/spsbin",return_geometry=True)
        scores,dec=detect(images[0],warp,valid,disp)
        gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(np.float32)/128
        yy,xx=np.indices(gt.shape,dtype=np.float32)
        eligible=(gt>0)&(xx>=gt)&(xx<1756)&(yy>=1.5)
        def truth_at(disparity):
            return masks[0].astype(int)+2*(cv2.remap(masks[1].astype(np.uint8),xx-disparity,yy-1.5,cv2.INTER_NEAREST)>0)
        truth=truth_at(gt)
        def counts(truth,region):
            return np.bincount(3*truth[region]+dec[region],minlength=12).reshape(4,3)
        mat=counts(truth,eligible)
        result[fid]=dict(counts=mat.tolist())
        if i<3:
            assert np.array_equal(mat.sum(1),np.sum(prior["records"][i]["confusion"],axis=1))
            total+=mat
        else:
            # Separate diagnostic: report both sparse public geometry and dense SPS geometry.
            for label,reg in zip("AB",ab["regions"]):
                x,y,u,v=reg["box"]
                box=np.zeros_like(valid)
                box[y:v,x:u]=True
                result[fid][label]=dict(public=counts(truth,box&eligible).tolist(),
                                        sps=counts(truth_at(disp),box&valid&(yy>=1.5)).tolist())
        draw(folder/f"pair-{i+1}.png",images,masks,scores,dec,disp,valid)
        print(fid,mat[1:3].tolist(),flush=True)
    (folder/"results.json").write_text(json.dumps(dict(rows=["clean","left wet","right wet","both wet"],
        columns=["abstain","left suspect","right suspect"],total=total.tolist(),frames=result),indent=2))
    print(total,flush=True)


if __name__=="__main__":
    main()
