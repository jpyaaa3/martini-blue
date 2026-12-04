"""Compare donor availability on identical clean and independently stained Sunny pairs."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from binocular_report import render
from run_sunny_pair import projection_scale, read_png
from sunny_binocular import DATA, ROOT, restore


def diagnostic(images, labels, start, destination):
    w, h = 704, 321
    sheet = Image.new("RGB", (2*w, 3*(h+32)), "#17232b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=19)
    for i,(array,label) in enumerate(zip(images,labels)):
        tile = Image.fromarray(array).resize((w,h), Image.Resampling.LANCZOS)
        ImageDraw.Draw(tile).rectangle((round(start*w/array.shape[1]),0,w-1,h-1),
                                       outline=(255,42,42),width=2)
        x,y = (i%2)*w,(i//2)*(h+32)
        draw.text((x+8,y+3),label,font=font,fill="white")
        sheet.paste(tile,(x,y+32))
    sheet.save(destination,quality=94,subsampling=0)


def overlay(photo, mask, color):
    result = photo.copy()
    result[mask] = .35*photo[mask]+.65*np.array(color)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    prior = ROOT/"artifacts/runs/sunny-surface12-20261204"
    frames = [r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open())
              if r["pilot"]=="1" and r["split"]=="dev"]
    old = list(csv.DictReader((prior/"frames.csv").open()))
    assert len(old)==len(frames)==12
    records = []
    for idx,(row,prev) in enumerate(zip(frames,old),1):
        fid = row["frame_id"]
        assert fid==prev["frame_id"]
        folder = args.out/f"{idx:02d}"
        folder.mkdir(parents=True)
        baseline = prior/folder.name
        a,b = [read_png(DATA/side/(fid+".png"),row[side+"_sha256"],rgb=True) for side in ("left","right")]
        out,eye,_,warp = restore(a,b,cfg)
        w = a.shape[1]//4*4
        a,b,out,eye,warp = [v[:,:w] for v in (a,b,out,eye,warp)]
        for name,img in [("left",a),("right",b),("restored",out),("eye_codes",eye),("aligned_right",warp)]:
            Image.fromarray(img).save(folder/(name+".png"))
        render(folder,fid,folder/"clean.jpg")
        clean = eye==3
        dirty = np.array(Image.open(baseline/"eye_codes.png"))==3
        assert int(dirty.sum())==int(prev["fallback"])
        start = math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
        inside = np.broadcast_to(np.arange(w)>=start,clean.shape)
        persistent = clean & dirty & inside
        new = ~clean & dirty & inside
        recovered = clean & ~dirty & inside
        n = int(inside.sum())
        counts = dict(pixels=n,clean_empty=int((clean&inside).sum()),dirty_empty=int((dirty&inside).sum()),
                      persistent=int(persistent.sum()),new=int(new.sum()),recovered=int(recovered.sum()),
                      always_valid=int((inside & ~dirty & ~clean).sum()))
        assert counts["persistent"]+counts["recovered"]==counts["clean_empty"]
        assert counts["persistent"]+counts["new"]==counts["dirty_empty"]
        assert counts["always_valid"]+counts["new"]+counts["clean_empty"]==n
        records.append(dict(index=idx,frame_id=fid,first_x=start,**counts))
        dirty_a = np.array(Image.open(baseline/"left.png"))
        dirty_warp = np.array(Image.open(baseline/"aligned_right.png"))
        images = [a,dirty_a,warp,dirty_warp,overlay(a,clean&inside,(45,170,255)),overlay(a,new,(255,172,20))]
        labels = ["Clean left","Contaminated left","Aligned right | clean pair","Aligned right | contaminated pair",
                  f"Blue: missing when clean   {100*counts['clean_empty']/n:.1f}%",
                  f"Amber: newly missing after drops   {100*counts['new']/n:.1f}%"]
        diagnostic(images,labels,start,folder/"comparison.jpg")
        print(idx,counts,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    sums={key:sum(r[key] for r in records) for key in counts}
    (args.out/"summary.json").write_text(json.dumps(sums,indent=2))


if __name__=="__main__":
    main()
