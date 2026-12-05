"""One fixed region per site, native-view counterfactual eye swap; no mask inputs to scores."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from assess_circle_maps import detect
from road_drops import _sample
from sunny_binocular import ROOT, DATA
from run_sunny_pair import read_png


def single_drop(rgb, center):
    # Same surface and refraction equations as road_drops.contaminate, one fixed ellipse.
    cx,cy=center
    h,w=rgb.shape[:2]
    rx,ry,angle,refraction=32.,36.,0.2,1.1
    radius=rx
    dirty=rgb.copy()
    mask=np.zeros((h,w),bool)
    ca, sa = math.cos(angle), math.sin(angle)
    # A conservative rectangle encloses the rotated ellipse.
    extent = math.ceil(max(rx, ry)) + 2
    x0, x1 = max(0, int(cx) - extent), min(w, int(cx) + extent + 1)
    y0, y1 = max(0, int(cy) - extent), min(h, int(cy) + extent + 1)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    u = ((xs - cx) * ca + (ys - cy) * sa) / rx
    v = (-(xs - cx) * sa + (ys - cy) * ca) / ry
    r = np.sqrt(u*u + v*v)
    # Radius gradient of a dome away from its singular outer rim.
    inv_height = 1 / np.sqrt(np.maximum(0.12, 1 - np.minimum(r, 1)**2))
    du = -refraction * rx * u * inv_height
    dv = -refraction * radius * v * inv_height
    dx, dy = du * ca - dv * sa, du * sa + dv * ca
    edge = np.clip((1 - r) * min(rx, ry) / 1.7, 0, 1)
    weight = edge**2 * (3 - 2*edge)
    displacement = weight * np.hypot(dx, dy)
    support = (weight >= 0.05) | (displacement >= 0.5)
    box = np.s_[y0:y1, x0:x1]
    warped = _sample(rgb, xs + dx, ys + dy)
    rim = np.exp(-((r - 0.88) / 0.095)**2)
    glint = np.exp(-((u + 0.39) / 0.23)**2 - ((v + 0.60) / 0.15)**2)
    shaded = warped * (1 - 0.19*rim[..., None])
    shaded += (255 - shaded) * (0.47 * glint[..., None])
    mixed = rgb[box] * (1 - weight[..., None]) + shaded * weight[..., None]
    dirty[box][support] = np.rint(mixed[support]).clip(0, 255).astype(np.uint8)
    mask[box]=support
    return dirty,mask


def crop(a,center,h):
    x,y=center
    return a[y-h:y+h+1,x-h:x+h+1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("upstream",type=Path)
    raw=parser.parse_args().upstream.read_text()
    assert hashlib.sha256(raw.encode()).hexdigest()=="9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a"
    source=compile(raw[raw.index("def K_Means"):raw.index("# Converting x,y")],"upstream","exec")
    cv2.setNumThreads(1)
    row=next(r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["frame_id"].endswith("09-33-46-722"))
    fid=row["frame_id"]
    clean=[read_png(DATA/key/(fid+".png"),row[key+"_sha256"],rgb=True) for key in ("left","right")]
    out=ROOT/"logs/runs/sunny-region-eye-swap-v1"
    out.mkdir(exist_ok=True)
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",18)
    bold=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",20)
    clean_scores=[detect(im,source)[0] for im in clean]
    disparity=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(float)/128
    result={}
    for name,center,title in (("glass",(835,436),"차창"),("tree",(1490,171),"나무")):
        # Use sparse ground-truth geometry only to place the intervention, never to predict.
        support=crop(disparity,center,24)
        if (support>0).sum()<10:
            support=crop(disparity,center,48)
        values=support[support>0]
        assert len(values)>=10
        shift=float(np.median(values))
        other=(round(center[0]-shift),int(np.floor(center[1]-1.5+0.5)))
        ncc=float(cv2.matchTemplate(crop(clean[0],center,40),crop(clean[1],other,40),cv2.TM_CCOEFF_NORMED)[0,0])
        centers=[center,other]
        dirty,truth=zip(*(single_drop(im,c) for im,c in zip(clean,centers)))
        assert all(np.array_equal(im[~mask],original[~mask]) for im,mask,original in zip(dirty,truth,clean))
        assert all(mask.sum()==crop(mask,c,48).sum() for mask,c in zip(truth,centers))
        dirty_scores=[detect(im,source)[0] for im in dirty]
        sheet=Image.new("RGB",(4*182+176,3*199+78),"#18232a")
        draw=ImageDraw.Draw(sheet)
        draw.text((8,3),title+"   |   동일 배경 위치, 97×97 고정 창",font=bold)
        for j,t in enumerate(("왼쪽 입력","오른쪽 입력","왼쪽 윤곽 점수","오른쪽 윤곽 점수")):
            draw.text((176+j*182,41),t,font=font)
        rows=[]
        for i,state in enumerate(("깨끗 / 깨끗","왼쪽만 물방울","오른쪽만 물방울")):
            flags=(i==1,i==2)
            inputs=[(dirty if flag else clean)[j] for j,flag in enumerate(flags)]
            maps=[(dirty_scores if flag else clean_scores)[j] for j,flag in enumerate(flags)]
            patches=[crop(m,c,48) for m,c in zip(maps,centers)]
            scores=[float(p.mean(dtype=np.float64)) for p in patches]
            diff=scores[0]-scores[1]
            rows.append(dict(left=scores[0],right=scores[1],difference=diff))
            y=73+i*199
            draw.text((8,y+50),state,font=bold)
            draw.text((8,y+83),f"L − R  {diff:+.3f}",font=font)
            for j,img in enumerate([crop(im,c,48) for im,c in zip(inputs,centers)]+[np.rint(p*255).astype(np.uint8) for p in patches]):
                tile=Image.fromarray(img).convert("RGB").resize((178,178),Image.Resampling.NEAREST)
                sheet.paste(tile,(176+182*j,y))
        sheet.save(out/(name+".png"))
        result[name]=dict(centers=centers,placement_disparity=shift,placement_samples=len(values),ncc=ncc,mask_pixels=[int(m.sum()) for m in truth],scores=rows)
    (out/"results.json").write_text(json.dumps(dict(frame=fid,scope="fixed 97x97 native windows",states=["clean","left wet","right wet"],sites=result),indent=2))
    print(result)


if __name__=="__main__":
    main()
