"""Measure selected semantic reference traces using whole-frame, native-scale OpenCV LSD."""
import argparse
import math
import time
from pathlib import Path
from statistics import mean

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__=="__main__":
    limit_cpu()
    wait_for_headroom(1.25)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sunny_matrix_io import ROOT, cases, cell_dir, checked_png, read_json, sha, write_json


def segments(detector,image,min_length):
    raw=detector.detect(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY))[0]
    if raw is None:
        return np.empty((0,2,2),np.float64)
    pair=raw.reshape(-1,2,2).astype(np.float64)
    return pair[np.linalg.norm(pair[:,1]-pair[:,0],axis=1)>=min_length]


def choose(anchor,raw,cfg):
    a,b=np.reshape(anchor["points"],(2,2))
    axis=(b-a)/np.linalg.norm(b-a)
    length=np.linalg.norm(b-a)
    direction=raw[:,1]-raw[:,0]
    delta=direction@axis
    aligned=np.abs(delta)/np.linalg.norm(direction,axis=1)>=math.cos(math.radians(cfg["anchor_angle_deg"]))
    candidates=[]
    for i in np.flatnonzero(aligned):
        t=(raw[i]-a)@axis
        lo=max(0,min(t))
        hi=min(length,max(t))
        if hi-lo<cfg["minimum_segment_px"]:
            continue
        xy=raw[i,0]+((np.array([lo,hi])-t[0])/delta[i])[:,None]*direction[i]
        distance=np.max(np.linalg.norm(xy-(a+np.array([lo,hi])[:,None]*axis),axis=1))
        if distance<=cfg["anchor_distance_px"]:
            candidates.append((hi-lo,-distance,i,xy))
    if not candidates:
        raise ValueError(f"No clean segment for {anchor['label']}")
    overlap,neg_distance,i,xy=max(candidates,key=lambda v:(v[0],v[1],-v[2]))
    return dict(**anchor,xy=xy.tolist(),original_segment=raw[i].tolist(),
                length=float(np.linalg.norm(xy[1]-xy[0])),anchor_distance=float(-neg_distance))


def trace_points(ref):
    a,b=np.array(ref["xy"])
    return np.linspace(a,b,math.ceil(np.linalg.norm(b-a))+1)


def supported(points,raw,cfg):
    axis=points[-1]-points[0]
    axis/=np.linalg.norm(axis)
    delta=raw[:,1]-raw[:,0]
    radius=cfg["match_distance_px"]
    nearby=((raw.max(axis=1)>=points.min(axis=0)-radius)&(raw.min(axis=1)<=points.max(axis=0)+radius)).all(axis=1)
    aligned=np.abs(delta@axis)>=np.linalg.norm(delta,axis=1)*math.cos(math.radians(cfg["match_angle_deg"]))
    kept=np.zeros(len(points),bool)
    for seg,d in zip(raw[nearby&aligned],delta[nearby&aligned]):
        t=np.clip(((points-seg[0])@d)/(d@d),0,1)
        kept|=(np.square(points-seg[0]-t[:,None]*d).sum(axis=1)<=radius**2)
    return kept


def longest_missing(kept):
    breaks=np.diff(np.r_[0,(~kept).astype(np.int8),0])
    lengths=np.flatnonzero(breaks==-1)-np.flatnonzero(breaks==1)
    return int(lengths.max()) if len(lengths) else 0


def contact_sheet(path,matrix,refs):
    font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",17)
    big=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",22)
    tile_w,tile_h=260,116
    cols=2
    step_h=153
    canvas=Image.new("RGB",(2*(2*tile_w+14)+16,68+math.ceil(len(refs)/cols)*step_h),"#f6f7f8")
    draw=ImageDraw.Draw(canvas)
    draw.text((13,8),"깨끗한 왼쪽에서 먼저 고정한 차선과 물체 윤곽",font=big,fill="#142b38")
    draw.text((13,42),"각 쌍은 동일한 원본 확대와 채점할 기준선이다. 초록선에 1px 간격의 표본을 둔다.",font=font,fill="#37515d")
    for i,r in enumerate(refs):
        dest=cell_dir(matrix,"mono","test",r["frame"],"clean")
        im=Image.fromarray(checked_png(dest/"input.png",read_json(dest/"mono.json")["files"]["input.png"]))
        p=np.array(r["xy"])
        cx,cy=p.mean(axis=0)
        factor=min((tile_w-30)/max(np.ptp(p[:,0]),32),(tile_h-22)/max(np.ptp(p[:,1]),32),2)
        ww,hh=round(tile_w/factor),round(tile_h/factor)
        x0=min(max(0,round(cx-ww/2)),im.width-ww)
        y0=min(max(0,round(cy-hh/2)),im.height-hh)
        crop=im.crop((x0,y0,x0+ww,y0+hh)).resize((tile_w,tile_h),Image.Resampling.LANCZOS)
        annotated=crop.copy()
        q=(p-[x0,y0])*[tile_w/ww,tile_h/hh]
        ImageDraw.Draw(annotated).line([tuple(i) for i in q],fill="#46ff8b",width=2)
        x=12+(i%cols)*(tile_w*2+14)
        y=68+(i//cols)*step_h
        draw.text((x,y),f"{r['label']} · {r['length']:.0f}px",font=font,fill="#152f3c")
        canvas.paste(crop,(x,y+29))
        canvas.paste(annotated,(x+tile_w,y+29))
    canvas.save(path,quality=94,subsampling=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verified",type=Path,help="Previously inspected clean references")
    parser.add_argument("--stereo",action="store_true")
    args=parser.parse_args()
    cfg=read_json(args.config)
    matrix=read_json(ROOT/cfg["matrix"])
    cv2.setNumThreads(1)
    lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    refs=[]
    fids=list(dict.fromkeys(a["frame"] for a in cfg["anchors"]))
    for fid in fids:
        dest=cell_dir(matrix,"mono","test",fid,"clean")
        digest=read_json(dest/"mono.json")["files"]["input.png"]
        clean=checked_png(dest/"input.png",digest)
        raw=segments(lsd,clean,cfg["minimum_segment_px"])
        for a in (a for a in cfg["anchors"] if a["frame"]==fid):
            ref=choose(a,raw,cfg)
            assert supported(trace_points(ref),raw,cfg).all()
            refs.append(dict(**ref,clean_sha256=digest))
    args.out.mkdir(parents=True,exist_ok=True)
    frozen=dict(config_sha256=sha(args.config),opencv=cv2.__version__,refs=refs)
    if args.verified and frozen!=read_json(args.verified):
        raise ValueError("Clean references differ from the visually verified selections")
    write_json(args.out/"references.json",frozen)
    contact_sheet(args.out/"clean-references.jpg",matrix,refs)
    if not args.verified:
        return
    rows=[]
    cpu_start,wall_start=time.process_time(),time.monotonic()
    for fid in fids:
        current=[r for r in refs if r["frame"]==fid]
        for condition in cases(matrix):
            wait_for_headroom(1.25)
            src=cell_dir(matrix,"mono","test",fid,condition)
            files=read_json(src/"mono.json")["files"]
            mask=checked_png(src/"mask.png",files["mask.png"])!=0
            images=[(m,src/(m+".png"),files[m+".png"]) for m in ("input","gan")]
            if args.stereo:
                for side in (["clean"] if condition=="clean" else ["clear","dirty"]):
                    folder=cell_dir(matrix,"stereo","test",fid,condition)/side
                    info=read_json(folder/"stereo.json")
                    images.extend((side+"-"+m,folder/(m+".png"),info["files"][m+".png"])
                                  for m in ("half","yam","fusion"))
            for method,path,digest in images:
                cp,wp=time.process_time(),time.monotonic()
                raw=segments(lsd,checked_png(path,digest),cfg["minimum_segment_px"])
                for ref in current:
                    points=trace_points(ref)
                    coords=np.rint(points).astype(int)
                    wet=mask[coords[:,1],coords[:,0]]
                    kept=supported(points,raw,cfg)
                    if condition=="clean" and method=="input":
                        assert kept.all()
                    rows.append(dict(frame=fid,condition=condition,method=method,png_sha256=digest,
                        label=ref["label"],category=ref["category"],points=len(points),kept=int(kept.sum()),
                        wet_points=int(wet.sum()),wet_kept=int((wet&kept).sum()),longest_gap=longest_missing(kept)))
                time.sleep(max(0,(time.process_time()-cp)/.12-(time.monotonic()-wp)))
        print(fid,len(rows),flush=True)
    summary={}
    for method in ("input","gan"):
        for cat in sorted({r["category"] for r in rows}):
            rs=[r for r in rows if r["method"]==method and r["category"]==cat and r["condition"]!="clean"]
            wp=sum(r["wet_points"] for r in rs)
            summary[f"{method}|{cat}"]=dict(traces=len({(r["frame"],r["label"]) for r in rs}),variants=len(rs),
                coverage=mean(r["kept"]/r["points"] for r in rs),longest_gap_mean_samples=mean(r["longest_gap"] for r in rs),
                wet_points=wp,wet_coverage=sum(r["wet_kept"] for r in rs)/wp if wp else None)
    write_json(args.out/"results.json",dict(records=rows,by_category=summary,config_sha256=sha(args.config),
                source_sha256=sha(Path(__file__)),references_sha256=sha(args.out/"references.json"),
                cpu_seconds=time.process_time()-cpu_start,wall_seconds=time.monotonic()-wall_start))


if __name__=="__main__":
    main()
