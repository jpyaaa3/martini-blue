"""Counterfactual eye swap with same-eye square-annulus subtraction."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from region_eye_swap import DATA, ROOT, crop, detect, read_png, single_drop


def local_score(score,center,width):
    inner=crop(score,center,48)
    outer=crop(score,center,48+width)
    ring=np.ones(outer.shape,bool)
    ring[width:-width,width:-width]=False
    assert ring.sum()==(97+2*width)**2-97**2
    a=float(inner.mean(dtype=np.float64))
    b=float(outer[ring].mean(dtype=np.float64))
    return dict(inner=a,ring=b,relative=a-b)


def tile(im):
    return Image.fromarray(im.astype(np.uint8)).convert("RGB").resize((226,226),Image.Resampling.NEAREST)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("upstream",type=Path)
    source=p.parse_args().upstream.read_text()
    assert hashlib.sha256(source.encode()).hexdigest()=="9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a"
    block=compile(source[source.index("def K_Means"):source.index("# Converting x,y")],"upstream","exec")
    cv2.setNumThreads(1)
    runs=ROOT/"logs/runs"
    prior=json.loads((runs/"sunny-region-eye-swap-v1/results.json").read_text())
    fid=prior["frame"]
    row=next(r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["frame_id"]==fid)
    clean=[read_png(DATA/k/(fid+".png"),row[k+"_sha256"],rgb=True) for k in ("left","right")]
    clean_maps=[detect(im,block)[0] for im in clean]
    out=runs/"sunny-region-ring-swap-v1"
    out.mkdir(exist_ok=True)
    result={}
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",18)
    for site,prev in prior["sites"].items():
        centers=prev["centers"]
        dirty=[single_drop(im,c)[0] for im,c in zip(clean,centers)]
        wet_maps=[detect(im,block)[0] for im in dirty]
        canvas=Image.new("RGB",(1092,864),"#15232c")
        draw=ImageDraw.Draw(canvas)
        name={"glass":"차창","tree":"나무"}[site]
        draw.text((8,4),name+"   |   노란 선 안쪽 97×97, 노란 선과 청록 선 사이가 12픽셀 배경 띠",font=font)
        for j,label in enumerate(["왼쪽 입력","오른쪽 입력","왼쪽: 주변 대비 점수","오른쪽: 주변 대비 점수"]):
            draw.text((164+230*j,40),label,font=font)
        rows=[]
        for i,label in enumerate(prior["states"]):
            images=[(dirty if i==j+1 else clean)[j] for j in range(2)]
            maps=[(wet_maps if i==j+1 else clean_maps)[j] for j in range(2)]
            record={}
            for width in (6,12,24):
                l,r=[local_score(m,c,width) for m,c in zip(maps,centers)]
                delta=l["relative"]-r["relative"]
                for k,v in (("left",l),("right",r)):
                    assert abs(prev["scores"][i][k]-v["inner"])<1e-8
                record[width]=dict(left=l,right=r,delta=delta)
            rows.append(record)
            y=73+i*258
            primary=record[12]
            draw.text((6,y+50),["양쪽 깨끗","왼쪽 물방울","오른쪽 물방울"][i],font=font)
            draw.text((6,y+85),f"L-R {primary['delta']:+.4f}",font=font)
            for j in range(4):
                eye=j%2
                center=centers[eye]
                if j<2:
                    im=crop(images[eye],center,68)
                else:
                    eye_data=primary[("left","right")[eye]]
                    excess=crop(maps[eye],center,68)-eye_data["ring"]
                    im=np.stack([np.interp(excess,[-0.25,0,0.25],[lo,64,hi]) for lo,hi in zip((54,158,214),(255,157,56))],axis=2)
                patch=tile(im)
                pen=ImageDraw.Draw(patch)
                for half,col in ((60,"#43dccf"),(48,"#ffdf5c")):
                    low=round((68-half)*226/137)
                    high=round((69+half)*226/137)-1
                    pen.rectangle((low,low,high,high),outline=col,width=1)
                canvas.paste(patch,(164+j*230,y))
                if j>=2:
                    draw.text((165+j*230,y+226),f"안 - 띠 = {eye_data['relative']:+.4f}",font=font)
        draw.text((8,838),"점수 색상: 주황 = 주변보다 높음 / 회색 = 같음 / 파랑 = 낮음 (양쪽 동일 척도 ±0.25)",font=font)
        canvas.save(out/(site+".png"))
        result[site]=rows
        print(site,[[round(r[w]["delta"],6) for r in rows] for w in (6,12,24)])
    (out/"results.json").write_text(json.dumps(dict(frame=fid,states=prior["states"],primary_width=12,sites=result),indent=2))


if __name__=="__main__":
    main()
