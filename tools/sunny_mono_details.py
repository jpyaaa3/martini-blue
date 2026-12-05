"""Explain the fixed monocular outputs using a clean pass and an input-only colour adjustment."""
import argparse
import time
from pathlib import Path
from statistics import mean

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__ == "__main__":
    limit_cpu()
    wait_for_headroom(1.25)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from score_restoration_pair import score_pair
from sunny_matrix_io import ROOT, cases, cell_dir, checked_png, log_dir, read_json, selected, sha, write_json


def match_input_colour(inp, output):
    """Subtract the lower median of output minus input, separately for each RGB channel."""
    corrected = np.empty_like(output)
    offsets = []
    for k in range(3):
        shift = np.subtract(output[:,:,k], inp[:,:,k], dtype=np.int16)
        hist = np.bincount((shift.ravel()+255), minlength=511)
        offset = int(np.searchsorted(hist.cumsum(), (shift.size-1)//2+1))-255
        corrected[:,:,k] = np.clip(output[:,:,k].astype(np.int16)-offset,0,255)
        offsets.append(offset)
    return corrected, offsets


def pixel_error(a,b):
    return np.abs(np.subtract(a,b,dtype=np.int16)).sum(axis=2,dtype=np.int16)


def region_report(regions, maps):
    result = {}
    for name, area in regions.items():
        n = int(np.count_nonzero(area))
        result[name] = dict(pixels=n, **{k:float(err[area].mean()/3) if n else None
                                         for k,err in maps.items()})
    return result


def choose_crops(clean, inp, mask, dist, size=128):
    gradient = cv2.Sobel(cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY),cv2.CV_32F,1,0)
    gradient_y = cv2.Sobel(cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY),cv2.CV_32F,0,1)
    texture = np.abs(gradient)+np.abs(gradient_y)
    integral = [cv2.integral(m.astype(np.float32),sdepth=cv2.CV_64F) for m in
                (mask,pixel_error(inp,clean),dist>32,texture)]
    candidates = []
    for y in range(0,clean.shape[0]-size+1,16):
        for x in range(0,clean.shape[1]-size+1,16):
            sums = [a[y+size,x+size]-a[y,x+size]-a[y+size,x]+a[y,x] for a in integral]
            candidates.append((x,y,*sums))
    wet = max((row for row in candidates if row[2]>=size**2*.25),key=lambda r:r[3])
    dry = max((row for row in candidates if row[4]==size**2),key=lambda r:r[5])
    return [(int(row[0]),int(row[1]),size) for row in (wet,dry)]


def zoom_figure(path, clean, inp, output, mask, dist, fid):
    boxes = choose_crops(clean,inp,mask,dist)
    canvas = Image.new("RGB",(1030,946),"#f6f7f8")
    draw = ImageDraw.Draw(canvas)
    fontpath = Path("C:/Windows/Fonts/malgun.ttf")
    if not fontpath.is_file():
        raise FileNotFoundError("A Korean font is required to render this report figure")
    normal = ImageFont.truetype(str(fontpath),20)
    small = ImageFont.truetype(str(fontpath),16)
    big = ImageFont.truetype(str(fontpath),25)
    draw.text((20,12),"같은 왼쪽 사진에서 물방울 안과 바깥을 추적",font=big,fill="#152532")
    draw.text((20,52),f"Sunny  {fid.split('_')[-1]}   ·   C07  큰 선명한 물방울, 목표 면적 15%",font=small,fill="#435561")
    loc = Image.fromarray(inp).resize((500,228),Image.Resampling.LANCZOS)
    ld = ImageDraw.Draw(loc)
    for (x,y,size),letter,color in zip(boxes,["A","B"],["#f8a034","#32c2dd"]):
        sx,sy = 500/inp.shape[1],228/inp.shape[0]
        px,py = round(x*sx),round(y*sy)
        ld.rectangle((px,py,round((x+size)*sx),round((y+size)*sy)),outline=color,width=3)
        ld.text((px+2,max(0,py-19)),letter,font=small,fill=color,stroke_width=1,stroke_fill="black")
    canvas.paste(loc,(20,88))
    draw.text((550,98),"A  물방울이 가린 위치",font=normal,fill="#9c5407")
    draw.text((550,139),"오염 입력에서 원본과의 오차가 큰 창",font=small,fill="#435561")
    draw.text((550,192),"B  처음부터 깨끗했던 위치",font=normal,fill="#12788a")
    draw.text((550,234),"테두리에서 32px 넘게 떨어진 윤곽",font=small,fill="#435561")
    draw.text((550,273),"아래 숫자는 각 확대 창의 RGB MAE (0–255).",font=small,fill="#435561")
    xcols=[191,590]
    for x,label in zip(xcols,["A  물방울 주변","B  정상부 윤곽"]):
        draw.text((x,331),label,font=normal,fill="#162835")
    labels=["깨끗한 원본","오염 입력","DeRaindrop"]
    details = []
    for j,(x,y,size) in enumerate(boxes):
        sl = np.s_[y:y+size,x:x+size]
        record = dict(x=x,y=y,size=size,wet_fraction=float(mask[sl].mean()),
                      input_mae=float(pixel_error(inp[sl],clean[sl]).mean()/3),
                      output_mae=float(pixel_error(output[sl],clean[sl]).mean()/3))
        details.append(record)
        for i,img in enumerate((clean,inp,output)):
            row_y=373+i*188
            crop=Image.fromarray(img[sl]).resize((176,176),Image.Resampling.NEAREST)
            canvas.paste(crop,(xcols[j],row_y))
            value=(0,record["input_mae"],record["output_mae"])[i]
            draw.text((xcols[j]+192,row_y+76),f"{value:.2f}",font=normal,fill="#213541")
            if j==0:
                draw.text((20,row_y+76),labels[i],font=normal,fill="#213541")
    canvas.save(path,quality=94,subsampling=0)
    return details


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=read_json(args.config)
    cv2.setNumThreads(1)
    index=read_json(log_dir(cfg,"mono")/"index.json")["cells"]
    lookup={(r["split"],r["frame"],r["condition"]):r for r in index}
    previous=read_json(ROOT/"logs/runs/sunny-water-matrix-rgb-v1/results.json")["cells"]
    raw={(r["split"],r["frame"],r["condition"]):r for r in previous}
    rows=[]
    view=None
    cpu_start,wall_start=time.process_time(),time.monotonic()
    for split,fid,_ in selected(cfg):
        clear=cell_dir(cfg,"mono",split,fid,"clean")
        clear_files=lookup[split,fid,"clean"]["files"]
        clean=checked_png(clear/"input.png",clear_files["input.png"])
        clean_out=checked_png(clear/"gan.png",clear_files["gan.png"])
        clean_error=pixel_error(clean_out,clean)
        for condition in cases(cfg):
            wait_for_headroom(1.25)
            cpu0,wall0=time.process_time(),time.monotonic()
            src=cell_dir(cfg,"mono",split,fid,condition)
            files=lookup[split,fid,condition]["files"]
            inp,out,wet=[checked_png(src/n,files[n]) for n in ("input.png","gan.png","mask.png")]
            wet=wet!=0
            corrected,offsets=match_input_colour(inp,out)
            adjusted=score_pair(clean,inp,corrected,wet)
            dist=(cv2.distanceTransform((~wet).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                  if wet.any() else np.full(wet.shape,np.inf,dtype=np.float32))
            reports=region_report({"wet":wet,"outside":~wet,"outside_0_to_16":(~wet)&(dist<=16),
                                   "outside_over_32":(~wet)&(dist>32)},
                                  {"input_mae":pixel_error(inp,clean),"wet_pass_mae":pixel_error(out,clean),
                                   "clean_pass_mae":clean_error,"pass_to_pass_mae":pixel_error(out,clean_out),
                                   "adjusted_mae":pixel_error(corrected,clean)})
            key=split,fid,condition
            assert abs(reports["outside"]["wet_pass_mae"]-raw[key]["outside_damage"])<1e-10
            if split=="test" and fid==cfg["frames"]["test"][3] and condition.startswith("c07"):
                view=dict(frame=fid,condition=condition,crops=zoom_figure(args.out.parent/"c07-local.jpg",clean,inp,out,wet,dist,fid))
            rows.append(dict(split=split,frame=fid,condition=condition,offset_rgb=offsets,
                             original_net=raw[key]["net_gain"],original_inside=raw[key]["inside_gain"],
                             adjusted=adjusted,regions=reports))
            time.sleep(max(0,(time.process_time()-cpu0)/.15-(time.monotonic()-wall0)))
        print(split,fid,len(rows),flush=True)
    assert view is not None and len(rows)==81
    summary={}
    for split in cfg["frames"]:
        summary[split]={}
        for condition in [*cases(cfg),"all_wet"]:
            group=[r for r in rows if r["split"]==split and (r["condition"]==condition or
                   (condition=="all_wet" and r["condition"]!="clean"))]
            summary[split][condition]=dict(n=len(group),original_net=mean(r["original_net"] for r in group),
                adjusted_net=mean(r["adjusted"]["net_gain"] for r in group),
                adjusted_inside=None if condition=="clean" else mean(r["adjusted"]["inside_gain"] for r in group),
                adjusted_damage=mean(r["adjusted"]["outside_damage"] for r in group),
                adjusted_net_wins=sum(r["adjusted"]["net_gain"]>0 for r in group),
                far={k:mean(r["regions"]["outside_over_32"][k] for r in group)
                     for k in ("wet_pass_mae","clean_pass_mae","pass_to_pass_mae","adjusted_mae")})
    write_json(args.out,dict(records=rows,by_split=summary,figure=view,method="RGB channel lower median(output-input), clipped output-offset",
                             config_sha256=sha(args.config),code_sha256=sha(Path(__file__)),
                             fixed_mono_index_sha256=sha(log_dir(cfg,"mono")/"index.json"),
                             cpu_seconds=time.process_time()-cpu_start,wall_seconds=time.monotonic()-wall_start))


if __name__=="__main__":
    main()
