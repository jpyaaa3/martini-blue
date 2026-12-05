"""Evaluate single-image waterdrop circle evidence. No training or GT-based selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sunny_binocular import ROOT, DATA
from run_sunny_pair import read_png
from road_drops import contaminate


def detect(image, source):
    # Common scale, preserve aspect ratio. Execute pinned author's detection block.
    w = 640
    h = round(w * image.shape[0] / image.shape[1])
    small = cv2.resize(image, (w,h), interpolation=cv2.INTER_AREA)
    context = dict(cv2=cv2, np=np, img=cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    cv2.setRNGSeed(42)
    exec(source, context)
    edge = context["canny"]
    circles = context["circles"]
    original = np.zeros(edge.shape, np.uint8)
    if circles is not None:
        for x,y,r in np.rint(circles[0]).astype(int):
            cv2.circle(original,(x,y),r,1,-1)
    # Dense version: normalized circle votes, over a fixed geometric range.
    # Each center casts its vote over the corresponding disk, max across hypotheses.
    evidence = np.zeros(edge.shape,np.float32)
    edges = (edge!=0).astype(np.float32)
    for radius in range(3,25):
        width = 2*radius+1
        ring = np.zeros((width,width),np.float32)
        cv2.circle(ring,(radius,radius),radius,1,1)
        votes = cv2.filter2D(edges,-1,ring/ring.sum(),borderType=cv2.BORDER_CONSTANT)
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(width,width))
        np.maximum(evidence,cv2.dilate(votes,disk),out=evidence)
    size=image.shape[1::-1]
    return (cv2.resize(evidence,size,interpolation=cv2.INTER_LINEAR).clip(0,1),
            cv2.resize(original,size,interpolation=cv2.INTER_NEAREST)>0,
            0 if circles is None else len(circles[0]))


def stats(scores, mask):
    # Exact AP on the delivered 16-bit score, grouping all ties.
    pos=np.bincount(scores[mask],minlength=65536)[::-1]
    all_pixels=np.bincount(scores.ravel(),minlength=65536)[::-1]
    prec=np.cumsum(pos)/np.maximum(1,np.cumsum(all_pixels))
    return float(np.dot(pos,prec)/pos.sum())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("upstream",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    raw=args.upstream.read_text()
    norm=raw.replace("\r\n","\n").encode()
    assert hashlib.sha256(norm).hexdigest()=='9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a'
    source=compile(raw[raw.index("def K_Means"):raw.index("# Converting x,y")],str(args.upstream),"exec")
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True,parents=True)
    reference=json.loads((ROOT/"logs/runs/sunny-atelili-dev3-v1/results.json").read_text())
    manifest={r["frame_id"]:r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open())}
    font=ImageFont.load_default(size=19)
    records=[]
    for n,rec in enumerate(reference["records"],1):
        fid=rec["frame"]
        row=manifest[fid]
        canvas=Image.new("RGB",(3*500,2*262),"#16222c")
        draw=ImageDraw.Draw(canvas)
        for j,(side,key) in enumerate((("L","left"),("R","right"))):
            clean=read_png(DATA/key/(fid+".png"),row[key+"_sha256"],rgb=True)
            image,gt,_=contaminate(clean,fid,side=side)
            Image.fromarray(cv2.resize(image,(640,291),interpolation=cv2.INTER_AREA)).save(args.out/f"{n}-{side}-input.png")
            evidence,original,num=detect(image,source)
            score=np.rint(evidence*65535).astype(np.uint16)
            Image.fromarray(score).save(args.out/f"{n}-{side}-score.png")
            Image.fromarray(gt.astype(np.uint8)*255).save(args.out/f"{n}-{side}-gt.png")
            assert np.array_equal(np.array(Image.open(args.out/f"{n}-{side}-score.png")),score)
            records.append(dict(frame=fid,side=side,ap=stats(score,gt),prevalence=float(gt.mean()),
                                original_circles=num,original_tp=int((original & gt).sum()),
                                original_flagged=int(original.sum()),positive=int(gt.sum())))
            for c,(im,label) in enumerate(((image,"Wet input"),(score/257,"Circle evidence  |  0 black - 1 white"),(gt*255,"Ground truth"))):
                tile=Image.fromarray(im.astype(np.uint8)).convert("RGB")
                canvas.paste(tile.resize((500,228),Image.Resampling.LANCZOS),(500*c,j*262+31))
                draw.text((500*c+6,j*262+3),f"{side}   {label}",font=font)
        canvas.save(args.out/f"pair-{n}.png")
    (args.out/"results.json").write_text(json.dumps(records,indent=2))
    print([(r["side"],round(r["ap"],3),r["original_circles"]) for r in records])


if __name__=="__main__":
    main()


