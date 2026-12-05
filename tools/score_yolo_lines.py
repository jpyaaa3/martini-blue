"""Downstream stability of unchanged rainy inputs vs their clean left frames."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from deraindrop import generate as renderer
from run_sunny_pair import read_png
from sunny_binocular import ROOT, DATA

LSD=cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
K=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))


def lines(im):
    raw=LSD.detect(cv.cvtColor(im,cv.COLOR_RGB2GRAY))[0]
    if raw is None:
        raw = np.empty((0, 4), dtype=np.float32)
    segments=[]
    maps=np.zeros((18,*im.shape[:2]),np.uint8)
    for x,y,a,b in raw.reshape(-1,4):
        length=np.hypot(a-x,b-y)
        if length<12: continue
        angle=np.arctan2(b-y,a-x)%np.pi
        k=int(angle*18/np.pi)%18
        n=1+int(np.ceil(length))
        xs=np.rint(np.linspace(x,a,n)).astype(int)
        ys=np.rint(np.linspace(y,b,n)).astype(int)
        visible=(xs>=0) & (xs<im.shape[1]) & (ys>=0) & (ys<im.shape[0])
        xs,ys=xs[visible],ys[visible]
        if len(xs)<2: continue
        keep=np.r_[True,(np.diff(xs)!=0)|(np.diff(ys)!=0)]
        xs,ys=xs[keep],ys[keep]
        maps[k,ys,xs]=1
        segments.append((k,ys,xs,angle))
    nearby=np.stack([cv.dilate(m,K) for m in maps])
    return segments,maps,np.maximum(np.maximum(nearby,np.roll(nearby,1,0)),np.roll(nearby,-1,0))


def gaps(s):
    padded=np.r_[False,s,False].astype(int)
    a=np.flatnonzero(np.diff(padded)==1)
    b=np.flatnonzero(np.diff(padded)==-1)
    return any(v-u>=5 and u>=5 and len(s)-v>=5 and s[u-5:u].sum()==0 and s[v:v+5].sum()==0 for u,v in zip(a,b))


def measure(clean,wet,mask):
    cs,cm,cn=clean
    ws,wm,wn=wet
    lost=(cm & (1-wn)).any(0)
    added=(wm & (1-cn)).any(0)
    boundary=cv.morphologyEx(mask.astype("uint8"),cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    dist=cv.distanceTransform(1-boundary,cv.DIST_L2,5)
    smooth=cv.GaussianBlur(mask.astype(np.float32),(0,0),2)
    tangent=np.arctan2(cv.Sobel(smooth,-1,0,1),cv.Sobel(smooth,-1,1,0))+np.pi/2
    rim=np.zeros_like(mask)
    for k,y,x,angle in ws:
        near=(dist[y,x]<=2) & (abs(np.cos(tangent[y,x]-angle))>=np.cos(np.deg2rad(20))) & (cn[k,y,x]==0)
        rim[y[near],x[near]]=True
    broken=sum(gaps(wn[k,y,x]==0) for k,y,x,_ in cs)
    return dict(reference=int(cm.any(0).sum()),lost=int(lost.sum()),added=int(added.sum()),rim=int(rim.sum()),
                segments=len(cs),broken=broken),lost,added,rim


def objects(rgb,model,demo):
    inp,scale=demo.letterbox(rgb)
    boxes=[]
    h,w=rgb.shape[:2]
    for x,y,b,hb,sc,cls in model.infer(inp):
        xy=np.clip(np.array([x,y,x+b,y+hb])/scale,0,[w-1,h-1,w-1,h-1])
        boxes.append(dict(cls=demo.classes[int(cls)],xy=xy.tolist(),score=float(sc)))
    return boxes


def match(a,b):
    ious=np.zeros((len(a),len(b)))
    for i,p in enumerate(a):
        for j,q in enumerate(b):
            if p["cls"]!=q["cls"]: continue
            v,w=np.array(p["xy"]),np.array(q["xy"])
            inter=np.maximum(0,np.minimum(v[2:],w[2:])-np.maximum(v[:2],w[:2])).prod()
            ious[i,j]=inter/((v[2:]-v[:2]).prod()+(w[2:]-w[:2]).prod()-inter+1e-8)
    valid=ious>=.5
    ii,jj=linear_sum_assignment(valid*(1+min(ious.shape)+ious),maximize=True)
    return [(int(i),int(j)) for i,j in zip(ii,jj) if valid[i,j]]


def mark(im,boxes,common,color):
    tile=Image.fromarray(im).resize((878,400))
    draw=ImageDraw.Draw(tile)
    for i,p in enumerate(boxes):
        x,y,a,b=np.array(p["xy"])*.5
        col="#69d99c" if i in common else color
        draw.rectangle((x,y,a,b),outline=col,width=1 if i in common else 3)
        if i not in common:
            draw.text((x,max(y-12,0)),p["cls"]+" %.2f"%p["score"],fill=col,stroke_width=1,stroke_fill="black")
    return tile


def detail(im,score):
    pooled=cv.boxFilter(score.astype("float32"),-1,(150,150),normalize=False)
    cy,cx=np.unravel_index(np.argmax(pooled[84:-84,84:-84]),pooled[84:-84,84:-84].shape)
    cy,cx=int(cy+84),int(cx+84)
    return (cx-80,cy-80,cx+80,cy+80)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("zoo",type=Path)
    zoo=p.parse_args().zoo.resolve()
    sys.path.insert(0,str(zoo))
    import demo
    cv.setNumThreads(3)
    checksum=hashlib.sha256((zoo/"weights.onnx").read_bytes()).hexdigest()
    assert checksum=="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
    model=demo.YoloX(str(zoo/"weights.onnx"),confThreshold=.5,nmsThreshold=.5)
    runs=ROOT/"logs/runs"
    out=runs/"sunny-yolo-lines-dev3-v1"
    out.mkdir(exist_ok=True)
    prior=json.loads((runs/"sunny-derain-mask-dev3-v1/results.json").read_text())
    ids=list(dict.fromkeys(r["frame"] for r in prior["records"]))
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        manifest={r["frame_id"]:r for r in csv.DictReader(f)}
    rows=[]
    for i,fid in enumerate(ids):
        raw=read_png(DATA/"left"/(fid+".png"),manifest[fid]["left_sha256"],rgb=True)
        clean=raw[:800,:1756].copy()
        a=objects(clean,model,demo)
        cl=lines(clean)
        for cfg in sorted(Path(renderer.__file__).parent.glob("c0*.json")):
            cond=cfg.stem
            wet,mask,_,_=renderer.generate(raw,json.loads(cfg.read_text()),fid,"L",0)
            assert np.array_equal(wet[~mask],clean[~mask])
            b=objects(wet,model,demo)
            pairs=match(a,b)
            ia={x for x,y in pairs}
            ib={y for x,y in pairs}
            lost_obj=[v["cls"] for j,v in enumerate(a) if j not in ia]
            new_obj=[v["cls"] for j,v in enumerate(b) if j not in ib]
            metric,lost,added,rim=measure(cl,lines(wet),mask)
            tag=f"{i+1}-{cond[:3]}"
            row=dict(frame=fid,tag=tag,condition=cond,clean_boxes=a,wet_boxes=b,matched=pairs,lost=lost_obj,new=new_obj,lines=metric)
            rows.append(row)
            canvas=Image.new("RGB",(1100,868),"#1b252d")
            d=ImageDraw.Draw(canvas)
            for j,(im,boxes,matched,col,lab) in enumerate(((clean,a,ia,"#ff5959","Clean: red = lost"),(wet,b,ib,"#48d8ff","Rain: cyan = new"))):
                d.text((j*550+4,5),lab+" / green = retained")
                canvas.paste(mark(im,boxes,matched,col).resize((548,250)),(j*550,26))
            for j,(score,label) in enumerate(((lost,"Missing original line support (red)"),(rim,"New rim-aligned line support (cyan)"))):
                box=detail(wet,score)
                d.text((j*550+5,282),label+f" / x={box[0]} y={box[1]}")
                for k,img in enumerate((clean,wet)):
                    tile=Image.fromarray(img).crop(box).resize((268,268))
                    canvas.paste(tile,(j*550+k*271,308))
                overlay=wet.copy()
                overlay[lost]=(255,70,55)
                overlay[added]=(250,198,40)
                overlay[rim]=(0,240,255)
                canvas.paste(Image.fromarray(overlay).crop(box).resize((268,268),Image.Resampling.NEAREST),(j*550+135,595))
            d.text((6,578),"Zoom pairs: clean | rainy. Below: lost red / new yellow / new on drop rim cyan.")
            canvas.save(out/(tag+".jpg"),quality=92)
        print(fid,len(a),flush=True)
    assert len(rows)==24
    (out/"results.json").write_text(json.dumps(dict(opencv=cv.__version__,commit=(zoo/"commit.txt").read_text(encoding="utf-8-sig").strip(),weights_sha256=checksum,records=rows),indent=2))
    for c in sorted({r["condition"] for r in rows}):
        rs=[r for r in rows if r["condition"]==c]
        m={k:sum(r["lines"][k] for r in rs) for k in rs[0]["lines"]}
        print(c,sum(len(r["matched"]) for r in rs),sum(len(r["lost"]) for r in rs),sum(len(r["new"]) for r in rs),m)
    print("lost",Counter(v for r in rows for v in r["lost"]),"new",Counter(v for r in rows for v in r["new"]))


if __name__=="__main__":
    main()
