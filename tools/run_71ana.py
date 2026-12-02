"""Evaluate the unchanged 71ana single-image detector on the frozen Sunny pilot."""
import argparse
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

from road_drops import contaminate
from sunny_manifest import sha256

ROOT = Path(__file__).resolve().parents[1]
REV = "cb451538d162030da21431c34211ea0b65c4ca70"
DETECTOR_SHA = "eccf9d98896da793a0e0ef799b4bf8db1db50f2e63e8587f5259579b3feac8d2"
COLORS = [(0, 211, 183), (255, 167, 24), (222, 68, 196)]


def accuracy(tp, fp, fn):
    def ratio(a,b):
        return a/b if b else None
    return dict(precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), iou=ratio(tp,tp+fp+fn),
                f1=ratio(2*tp,2*tp+fp+fn))


def draw_overlay(original, masks):
    image = original.copy()
    for region, color in zip(masks,COLORS):
        image[region] = np.rint(0.34*original[region] + 0.66*np.array(color)).astype(np.uint8)
    return Image.fromarray(image)


def font(size):
    for face in ["segoeui.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(face,size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    if sha256(args.source) != DETECTOR_SHA:
        raise ValueError("Unexpected upstream source checksum")
    spec=importlib.util.spec_from_file_location("upstream_71ana",args.source)
    detector=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detector)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(p.name!="console.log" for p in out.iterdir()):
        raise FileExistsError(out)
    with (ROOT/"manifests/sunny-v1.csv").open(encoding="ascii",newline="") as handle:
        frames=[r for r in csv.DictReader(handle) if r["split"]=="dev" and r["pilot"]=="1"]
    assert len(frames)==12
    sheet=Image.new("RGB",(1500,1180),"#f4f6f7")
    draw=ImageDraw.Draw(sheet)
    draw.text((24,12),"DrivingStereo Sunny   /   Raindrop detection on 12 road photographs",font=font(34),fill="#142d38")
    for x,col,label in zip([30,420,850],COLORS,["Correct detection (TP)","Missed drop (FN)","False alarm (FP)"]):
        draw.rectangle((x,73,x+24,92),fill=col)
        draw.text((x+35,64),label,font=font(23),fill="#223542")
    rows=[]
    for i,row in enumerate(frames):
        frame=row["frame_id"]
        src=ROOT/"data/DrivingStereo/Sunny/left"/(frame+".png")
        if sha256(src)!=row["left_sha256"]:
            raise ValueError("Frame hash mismatch: "+frame)
        original=np.array(Image.open(src).convert("RGB"))
        dirty, truth, settings=contaminate(original,frame)
        t=time.perf_counter()
        small=detector.resize_image(cv2.cvtColor(dirty,cv2.COLOR_RGB2BGR))
        found, contours=detector.detect_raindrops(small,debug=False)
        height,width=original.shape[:2]
        pred=cv2.resize(found,(width,height),interpolation=cv2.INTER_NEAREST)>0
        elapsed=time.perf_counter()-t
        # Inference is complete. The scoring/overlay uses the common 1756x800 ROI.
        roi_w=width-width%4
        original_roi=original[:,:roi_w]
        roi=truth[:,:roi_w]
        test=pred[:,:roi_w]
        tp,fn,fp=roi&test,roi&~test,~roi&test
        a,b,c=map(int,(tp.sum(),fp.sum(),fn.sum()))
        measures=accuracy(a,b,c)
        folder=out/frame
        folder.mkdir()
        for name,array in (("input",dirty),("prediction",pred),("truth",truth)):
            Image.fromarray(array.astype(np.uint8)*255 if array.dtype==bool else array).save(folder/(name+".png"))
        overlay=draw_overlay(original_roi,(tp,fn,fp))
        overlay.save(folder/"overlay.png")
        x=21+(i%3)*493
        y=114+(i//3)*264
        stamp=frame.split("_")[1][11:].replace("-",":",2)
        draw.text((x,y),f"{i+1:02d}   {stamp}    IoU {measures['iou']:.3f}",font=font(21),fill="#173041")
        sheet.paste(overlay.resize((474,216),Image.Resampling.LANCZOS),(x,y+33))
        rows.append(dict(frame_id=frame,seed=settings["seed"],drops=settings["drop_count"],tp=a,fp=b,fn=c,
                         tn=int((~roi&~test).sum()),upstream_contours=len(contours),**measures,
                         input_sha256=sha256(folder/"input.png"),pred_sha256=sha256(folder/"prediction.png"),
                         mask_sha256=sha256(folder/"truth.png"),overlay_sha256=sha256(folder/"overlay.png"),
                         elapsed_s=round(elapsed,4)))
    sheet.save(out/"overview.png")
    with (out/"frames.csv").open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    totals={k:sum(r[k] for r in rows) for k in ["tp","fp","fn","tn"]}
    summary=dict(run="71ana single-image defaults; fixed 12 development frames",upstream_commit=REV,
                 upstream_sha256=DETECTOR_SHA,opencv=cv2.__version__,numpy=np.__version__,pillow=PIL.__version__,
                 resized_wh=list(small.shape[1::-1]),eval_wh=[roi_w,height],frames=len(rows),
                 colors_rgb=dict(zip(["tp","fn","fp"],COLORS)),total_pixels=totals,
                 pooled=accuracy(totals["tp"],totals["fp"],totals["fn"]),
                 macro={k:float(np.mean([r[k] for r in rows])) for k in ["precision","recall","iou","f1"]})
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
