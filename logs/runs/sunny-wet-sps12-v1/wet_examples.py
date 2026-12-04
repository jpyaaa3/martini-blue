"""Supplemental evaluation-only crops of the first fixed pilot pair."""
import csv
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from road_drops import contaminate
from sunny_binocular import DATA

src,dst=map(Path,sys.argv[1:])
r=next(csv.DictReader((src/"frames.csv").open()))
fid=r["frame"]
folder=src/"01"
clean=np.array(Image.open(DATA/"left"/(fid+".png")))[:,:1756]
full=np.array(Image.open(DATA/"left"/(fid+".png")))
_,mask,_=contaminate(full,fid,side="L")
mask=mask[:,:1756]
left,old,sps=[np.array(Image.open(folder/(n+".png")))[:,:1756] for n in ("wet","previous_shifted","restored")]
def error(img):
    return abs(img.astype(np.int16)-clean).mean(2)
gain=(error(left)-error(sps))*mask
harm=error(sps)*(~mask)
def select(scores):
    return max((scores[y:y+128,x:x+256].sum(),x,y) for y in range(0,673,32) for x in range(0,1501,32))[1:]
g,h=select(gain),select(harm)
canvas=Image.new("RGB",(1024,2*190),"#17232b")
draw=ImageDraw.Draw(canvas)
font=ImageFont.load_default(size=16)
for row,(xy,title) in enumerate([(g,"Largest net gain inside drops"),(h,"Largest error introduced outside drops")]):
    x,y=xy
    draw.text((8,190*row+2),f"Frame 01 | {title} | left x={x}, y={y}",font=font,fill="white")
    for col,(img,caption) in enumerate([(left,"Wet input"),(old,"Previous"),(sps,"SPS"),(clean,"Clean reference")]):
        draw.text((col*256+8,190*row+24),caption,font=font,fill="white")
        canvas.paste(Image.fromarray(img[y:y+128,x:x+256]),(col*256,190*row+48))
canvas.save(dst/"examples.jpg",quality=96,subsampling=0)
