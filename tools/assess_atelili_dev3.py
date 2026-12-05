"""Run the pinned atelili CLI per eye. Public disparity is used only for scoring."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sunny_binocular import ROOT, DATA
from run_sunny_pair import read_png
from road_drops import contaminate


def detect(image, name, folder, executable):
    path = folder / (name + ".png")
    Image.fromarray(image).save(path)
    subprocess.run([sys.executable, str(executable), "-i", str(path)], cwd=folder, check=True)
    raw = cv2.imread(str(folder / "binary_mask" / ("mask_" + path.name)), cv2.IMREAD_GRAYSCALE)
    assert raw.shape == (380, 640)
    return cv2.resize(raw, image.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0


def native_counts(truth, pred):
    inner = cv2.erode(truth.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rim = truth & ~inner
    counts = {}
    for label, mask in (("rim", rim), ("inner", inner), ("clean", ~truth)):
        counts[label] = [int((mask & pred).sum()), int(mask.sum())]
    return counts


def panel(path, clean, dirty, masks, preds):
    canvas = Image.new("RGB", (1280, 3*324+32), "#17232b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=19)
    for i in range(2):
        diagnostic = dirty[i].copy()
        truth, predicted = masks[i], preds[i]
        for region, color in [(truth & predicted,(50,225,115)),(truth & ~predicted,(235,160,35)),(~truth & predicted,(245,55,77))]:
            diagnostic[region] = np.rint(0.25*diagnostic[region]+0.75*np.array(color))
        for j,(im,label) in enumerate([(clean[i],"Clean"),(dirty[i],"Wet"),(diagnostic,"Detection")]):
            x, y = 640*i,324*j
            draw.text((x+8,y+3),label+" | "+["Left","Right"][i],font=font)
            canvas.paste(Image.fromarray(im).resize((640,291),Image.Resampling.LANCZOS),(x,y+30))
    draw.text((8,973),"Green: detected drop pixels     Amber: missed drop pixels     Red: false alarms",font=font)
    canvas.save(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    assert hashlib.sha256(args.upstream.read_bytes()).hexdigest()=="c0bdd700cb453c76d86b541b62b0ebbf234a3913d33ecf6e8ceb43418fe0a110"
    rows=[r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["split"]=="dev" and r["pilot"]=="1"]
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        script=folder/"detector.py"
        source=args.upstream.read_text()
        for name in ("cnts","cnts1"):
            line=f"{name} = {name}[0] if len({name}) == 2 else {name}[1]"
            assert source.count(line)==1
            source=source.replace(line,line+f"\n    {name} = list({name})")
        script.write_text(source)
        for r in (rows[0],rows[len(rows)//2],rows[-1]):
            fid=r["frame_id"]
            clean=[read_png(DATA/k/(fid+".png"),r[k+"_sha256"],rgb=True) for k in ("left","right")]
            dirty,masks,preds=[],[],[]
            for image,side in zip(clean,("L","R")):
                wet,mask,_=contaminate(image,fid,side=side)
                dirty.append(wet)
                masks.append(mask)
                preds.append(detect(wet,side,folder,script))
            # No correspondence or ground truth enters detection.
            gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(np.float32)/128
            yy,xx=np.indices(gt.shape,dtype=np.float32)
            valid=(gt>0)&(xx>=gt)&(xx<1756)&(yy>=1.5)
            def right_at_left(mask):
                return cv2.remap(mask.astype(np.uint8),xx-gt,yy-1.5,cv2.INTER_NEAREST)>0
            truth=masks[0].astype(int)+2*right_at_left(masks[1])
            prediction=preds[0].astype(int)+2*right_at_left(preds[1])
            matrix=np.bincount(4*truth[valid]+prediction[valid],minlength=16).reshape(4,4)
            records.append(dict(frame=fid,confusion=matrix.tolist(),native=[native_counts(m,p) for m,p in zip(masks,preds)]))
            panel(args.out/(fid+".jpg"),clean,dirty,masks,preds)
    total=np.sum([r["confusion"] for r in records],axis=0)
    counts={k:np.sum([eye[k] for r in records for eye in r["native"]],axis=0).tolist() for k in ("rim","inner","clean")}
    result=dict(order=["neither","left","right","both"],records=records,total=total.tolist(),native=counts)
    (args.out/"results.json").write_text(json.dumps(result,indent=2))
    print(total,counts)


if __name__=="__main__":
    main()

