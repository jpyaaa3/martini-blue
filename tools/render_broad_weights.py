"""Render the broad-blend experiment, using its frozen weighted reconstruction."""
import math

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from run_sunny_pair import projection_scale
from sps_pilot import sheet


def render(out, fid, data, clean, wet, warp, restored, weight, valid, eligible, truth):
    roi=np.s_[:,:1756]
    overlap=math.ceil(projection_scale(data/"calibration"/(fid.split("_")[0]+".txt"))/20)
    sheet(out/"scene.jpg",[*clean,*wet,warp,restored],
          ["Clean left","Clean right","Wet left","Wet right","Aligned right","Broad blend | restored left"],
          roi,overlap,outline_from=4)
    rgb=np.zeros((*valid.shape,3),np.uint8)
    for channel,(a,b,c) in enumerate(zip((247,151,48),(113,113,113),(0,217,237))):
        rgb[:,:,channel]=np.interp(weight,[0,.5,1],[a,b,c]).astype(np.uint8)
    rgb[~valid]=[24,20,33]
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",18)
    medium=ImageFont.truetype("C:/Windows/Fonts/malgunbd.ttf",20)
    canvas=Image.new("RGB",(1100,910),"#17232b")
    draw=ImageDraw.Draw(canvas)
    draw.text((10,4),"오른쪽 배합비     주황 0% (왼쪽 유지)      회색 50%      청록 100% (오른쪽 복사)      검정: 대응 없음",font=font)
    w,h=1100,501
    canvas.paste(Image.fromarray(rgb[roi]).resize((w,h),Image.Resampling.BILINEAR),(0,33))
    y0=542
    for j,title in enumerate(["깨끗한 왼쪽","오염된 왼쪽","정렬된 오른쪽","오른쪽 배합비","복원된 왼쪽"]):
        draw.text((j*220+5,y0),title,font=font)
    stats=[]
    for k,code in enumerate((1,2)):
        # Select a window rich in independently verified one-sided drop pixels.
        # Use only truth/sample density for selection, never fusion/error values.
        mask=(eligible & (truth==code) & valid)
        cw,ch=116,62
        integral=cv2.integral(mask.astype(np.uint8))
        counts=integral[ch:,cw:]-integral[:-ch,cw:]-integral[ch:,:-cw]+integral[:-ch,:-cw]
        y,x=np.unravel_index(np.argmax(counts[:, :1756-cw+1]),counts[:, :1756-cw+1].shape)
        sl=np.s_[y:y+ch,x:x+cw]
        sel=mask[sl]
        avg=weight[sl][sel].mean()
        mae=[np.abs(im[sl][sel].astype(float)-clean[0][sl][sel]).mean() for im in (wet[0],restored)]
        label="AB"[k]
        rect=(int(x*w/1756),33+int(y*h/800),int((x+cw)*w/1756),33+int((y+ch)*h/800))
        draw.rectangle(rect,outline="white",width=2)
        draw.text((rect[0]+1,rect[1]-23 if rect[1]>56 else rect[1]+1),label,font=medium,stroke_width=1,stroke_fill="black")
        top=y0+35+k*163
        draw.text((5,top),f"{label}    "+["왼쪽만 젖은","오른쪽만 젖은"][k]+f" 채점 픽셀 {sel.sum():,}개   ·   오른쪽 평균 {avg:.1%}   ·   오차 {mae[0]:.1f} → {mae[1]:.1f}",font=font)
        for j,im in enumerate([clean[0],wet[0],warp,rgb,restored]):
            canvas.paste(Image.fromarray(im[sl]).resize((218,117),Image.Resampling.NEAREST),(220*j,top+30))
        stats.append((label,int(sel.sum()),float(avg),mae))
    canvas.save(out/"weight-examples.png")
    print("crops",stats,"exact half among valid",float((weight[roi][valid[roi]]==.5).mean()))
