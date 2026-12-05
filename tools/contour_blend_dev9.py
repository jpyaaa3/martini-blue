"""Broad blending diagnostic on the first dev9 frame (selection independent of outcomes)."""
import csv
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import argparse
import hashlib
import math
from assess_circle_maps import detect
from sps_pilot import sheet
from run_sunny_pair import projection_scale
from edge_continuity_dev3 import DATA,ROOT,contaminate,read_png
from stereo_fusion import fuse


# Glass interiors manually marked on clean left frames before scoring.
GLASS={
 "09-32-04-060":[[(0,480),(36,462),(236,457),(210,518),(0,518)],[(290,463),(307,456),(331,510),(297,515)]],
 "09-33-46-722":[[(744,382),(1086,382),(1086,503),(705,503)]],
 "09-37-33-301":[[(671,419),(697,402),(765,398),(763,420)],[(785,400),(811,402),(851,421),(783,420)]],
 "09-38-17-828":[[(180,457),(445,459),(465,481),(328,481),(290,495),(165,495)]]}


def measure(mask, before, after, candidate):
    change=before[mask]-after[mask]
    return dict(n=int(mask.sum()),candidate=int((mask&candidate).sum()),
                input=int(before[mask].sum()),output=int(after[mask].sum()),
                gain=int(np.maximum(change,0).sum()),harm=int(np.maximum(-change,0).sum()),
                improved=int((change>0).sum()),worsened=int((change<0).sum()))


def render(out, fid, clean, wet, warp, restored, candidate, masks, glass, before, after):
    delta=before-after
    selected=[]
    for sel,metric in [(masks[0]&candidate,delta),(glass&~masks[0]&candidate,-delta)]:
        values=np.maximum(metric,0)*sel
        w,h=128,76
        summed=cv2.integral(values.astype(np.float32),sdepth=cv2.CV_64F)
        block=summed[h:,w:]-summed[:-h,w:]-summed[h:,:-w]+summed[:-h,:-w]
        if len(selected)==1:
            # Show a glass false positive even in a crop with no left droplet.
            wi=cv2.integral(masks[0].astype(np.uint8))
            drops=wi[h:,w:]-wi[:-h,w:]-wi[h:,:-w]+wi[:-h,:-w]
            block[drops>0]=-1
        y,x=np.unravel_index(np.argmax(block[:,:1756-w+1]),block[:,:1756-w+1].shape)
        sl=np.s_[y:y+h,x:x+w]
        chosen=sel[sl]
        assert chosen.any()
        selected.append((sl,chosen,[int(x),int(y),w,h],float(before[sl][chosen].mean()/3),float(after[sl][chosen].mean()/3)))
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",19)
    canvas=Image.new("RGB",(5*240,2*205+32),"#16212a")
    draw=ImageDraw.Draw(canvas)
    for j,title in enumerate(["깨끗한 왼쪽","오염된 왼쪽","혼합 후보 / 채점 위치","정렬된 오른쪽","복원된 왼쪽"]):
        draw.text((240*j+3,3),title,font=font)
    for i,(sl,chosen,box,a,b) in enumerate(selected):
        top=32+i*205
        draw.text((4,top),f"{['A  왼쪽 물방울','B  정상 차량 유리'][i]}     채점 {chosen.sum()} px     MAE {a:.2f} → {b:.2f}",font=font)
        mark=(wet[0][sl].astype(float)*0.4)
        mark[candidate[sl]]=0.4*wet[0][sl][candidate[sl]]+np.array([20,80,80])
        mark[chosen]=0.35*wet[0][sl][chosen]+np.array([160,85,0])
        for j,im in enumerate([clean[0][sl],wet[0][sl],mark,warp[sl],restored[sl]]):
            canvas.paste(Image.fromarray(im.astype(np.uint8)).resize((238,142),Image.Resampling.NEAREST),(240*j,top+33))
    canvas.save(out/"crops.png")
    start=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
    sheet(out/"scene.jpg",[*clean,*wet,warp,restored],["Clean left","Clean right","Wet left","Wet right","Aligned right","Restored left | contour regions"],np.s_[:,:1756],start,outline_from=4)
    return [dict(xywh=p[2],pixels=int(p[1].sum()),before=p[3],after=p[4]) for p in selected]


def prepare_blend(fid, source, *, include_mix=False):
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
    evidence,_,_=detect(wet[0],source)
    prepared = clean,wet,masks,warp,valid,xx,evidence,mix(weight)
    if include_mix:
        return prepared, weight, mix(valid * 0.5)
    return prepared


def evaluate(fid, source, out):
    clean,wet,masks,warp,valid,xx,evidence,blended=prepare_blend(fid,source)
    candidate=(evidence>=0.25)&valid
    restored=np.where(candidate[:,:,None],blended,wet[0])
    assert np.array_equal(restored[~candidate],wet[0][~candidate])
    roi=xx<1756
    before=np.abs(wet[0].astype(np.int16)-clean[0]).sum(2,dtype=np.int32)
    after=np.abs(restored.astype(np.int16)-clean[0]).sum(2,dtype=np.int32)
    assert not before[~masks[0]].any()
    glass=np.zeros(valid.shape,np.uint8)
    for polygon in GLASS.get(fid[-12:],[]):
        cv2.fillPoly(glass,[np.array(polygon,np.int32)],1)
    glass=glass.astype(bool)
    groups=dict(whole=roi,drop=roi&masks[0],normal=roi&~masks[0],glass=roi&glass&~masks[0])
    stats={k:measure(v,before,after,candidate) for k,v in groups.items()}
    if fid.endswith("09-33-46-722"):
        stats["examples"]=render(out,fid,clean,wet,warp,restored,candidate,masks,glass,before,after)
    return stats


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("upstream",type=Path)
    args=parser.parse_args()
    raw=args.upstream.read_text()
    assert hashlib.sha256(raw.encode()).hexdigest()=="9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a"
    source=compile(raw[raw.index("def K_Means"):raw.index("# Converting x,y")],str(args.upstream),"exec")
    cv2.setNumThreads(1)
    runs=ROOT/"logs/runs"
    out=runs/"sunny-contour-blend-dev9-v1"
    out.mkdir(exist_ok=True)
    frames={}
    ids=json.loads((runs/"sunny-edge-tolerance-dev9-v1/results.json").read_text())["frames"]
    for fid in sorted(ids):
        frames[fid]=evaluate(fid,source,out)
        print(fid,flush=True)
    assert len(frames)==9
    agg={}
    for k in ("whole","drop","normal","glass"):
        values=[v[k] for v in frames.values()]
        agg[k]={field:sum(v[field] for v in values) for field in values[0]}
        t=agg[k]
        assert t["input"]-t["output"]==t["gain"]-t["harm"]
    assert agg["whole"]["output"]==agg["drop"]["output"]+agg["normal"]["output"]
    (out/"results.json").write_text(json.dumps(dict(frames=frames,total=agg,glass_polygons=GLASS),indent=2))
    print(agg)


if __name__=="__main__":
    main()
