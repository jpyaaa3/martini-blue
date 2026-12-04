import csv
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

base=Path("artifacts/runs/sunny-binocular12-20261204")
dest=Path("logs/runs")/base.name
rows=list(csv.DictReader((base/"frames.csv").open()))
assert len(rows)==12
for r in rows:
    folder=base/f"{int(r['index']):02d}"
    def load(name):
        return np.asarray(Image.open(folder/(name+".png")))
    eye=load("eye_codes")
    assert int((eye==2).sum())==int(r["right_used"])
    assert np.array_equal(load("restored"),np.where((eye==2)[...,None],load("aligned_right"),load("left")))
    pilot=Path("artifacts/runs/sunny-71ana-pilot12-20261202")/r["frame_id"]/"input.png"
    assert np.array_equal(load("left"),np.asarray(Image.open(pilot))[:,:1756])
    for name in ["comparison","detail"]:
        shutil.copyfile(folder/(name+".jpg"),dest/(folder.name+"_"+name+".jpg"))
for name in ["frames.csv","summary.json"]:
    shutil.copyfile(base/name,dest/name)
with Image.open(base/"overview.jpg") as src:
    gallery=Image.new("RGB",(src.width,src.height+40),"#17232b")
    gallery.paste(src,(0,40))
    draw=ImageDraw.Draw(gallery)
    for x,col,text in [(12,"#00e1cb","Right used"),(232,"#ffb519","Left selected"),(475,"#8c72b9","No donor: left retained"),(865,"#eeeeee","No tint: default left")]:
        draw.rectangle((x,12,x+14,26),fill=col)
        draw.text((x+21,7),text,font=ImageFont.load_default(size=18),fill="white")
    gallery.save(dest/"overview.jpg",quality=94)
print(json.loads((base/"summary.json").read_text()))

# Post-run illustration only: use reference RGB to select contrasting tiles.
examples={}
for r in rows:
    folder=base/f"{int(r['index']):02d}"
    clean=np.asarray(Image.open(Path("data/DrivingStereo/Sunny/left")/(r["frame_id"]+".png")))[:,:1756]
    left=load("left")
    warped=load("aligned_right")
    choice=load("choice")
    result=load("restored")
    gain=(abs(left.astype(float)-clean)-abs(result.astype(float)-clean)).mean(2)
    for y in range(0,641,80):
        for x in range(0,1437,160):
            box=np.s_[y:y+160,x:x+320]
            avg=float(gain[box].mean())
            for sign,name in [(1,"Best"),(-1,"Worst")]:
                if sign*avg>examples.get(name,(-1e9,))[0]:
                    examples[name]=(sign*avg,folder.name,x,y,[img[box].copy() for img in (left,warped,choice,result,clean)])
canvas=Image.new("RGB",(1600,485),"#17232b")
d=ImageDraw.Draw(canvas)
font=ImageFont.load_default(size=19)
for j,title in enumerate(["Contaminated left","Aligned right","Eye selected","Restored left","Clean left (reference)"]):
    d.text((j*320+8,8),title,font=font,fill="white")
for i,(name,record) in enumerate(examples.items()):
    score,idx,x,y,images=record
    top=42+i*212
    d.text((9,top),f"{name} change on sampled tiles   |   frame {idx}   |   left x={x}, y={y}",font=font,fill="white")
    for j,img in enumerate(images):
        canvas.paste(Image.fromarray(img),(j*320,top+31))
d.text((10,458),"Cyan: use right    /    Gold: select left    /    Purple: no reliable donor, keep left    /    Untinted: keep left",font=font,fill="white")
canvas.save(dest/"examples.jpg",quality=95)
