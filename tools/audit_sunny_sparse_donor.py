"""Post-hoc stereo donor audit on only those left pixels with an official disparity."""
import argparse
import time
from pathlib import Path
from statistics import mean

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__=="__main__":
    limit_cpu()
    wait_for_headroom(1.25)

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sunny_matrix_io import DATA, cases, cell_dir, checked_png, read_json, selected, sha, write_json


class DonorSamples:
    def __init__(self, raw, down):
        if raw.dtype!=np.uint16 or raw.ndim!=2:
            raise ValueError("Expected a non-negative uint16 Sunny disparity image in units of 1/128 pixel")
        self.gt=raw>0
        yy,xx=np.nonzero(self.gt)
        xr=xx-raw[yy,xx].astype(np.float64)/128
        yr=yy.astype(np.float64)-down
        h,w=raw.shape
        valid=(xr>=0)&(xr<=w-1)&(yr>=0)&(yr<=h-1)
        self.y,self.x=yy[valid],xx[valid]
        self.yr,self.xr=yr[valid],xr[valid]
        y0=self.yr.astype(np.int32)
        x0=self.xr.astype(np.int32)
        fy,fx=self.yr-y0,self.xr-x0
        y1=np.minimum(y0+1,h-1)
        x1=np.minimum(x0+1,w-1)
        self.support=[(y0,x0,(1-fy)*(1-fx)),(y0,x1,(1-fy)*fx),(y1,x0,fy*(1-fx)),(y1,x1,fy*fx)]

    def rgb(self, image):
        acc=np.zeros((len(self.y),3),np.float64)
        for y,x,weight in self.support:
            acc+=image[y,x]*weight[:,None]
        return np.rint(acc).astype(np.uint8)

    def contaminated(self,mask):
        wet=np.zeros(len(self.y),bool)
        for y,x,weight in self.support:
            wet|=(weight>0)&mask[y,x]
        return wet


def error(a,b):
    return np.abs(np.subtract(a,b,dtype=np.int16)).sum(axis=1,dtype=np.int16)


def check_geometry():
    d=np.zeros((4,5),np.uint16)
    d[2,2]=64
    d[0,0]=64
    y,x=np.indices(d.shape)
    ramp=np.repeat((x*10+y*20).astype(np.uint8)[:,:,None],3,axis=2)
    probe=DonorSamples(d,1.5)
    assert len(probe.x)==1 and probe.gt.sum()==2 and tuple(probe.rgb(ramp)[0])==(25,25,25)
    mask=np.zeros(d.shape,bool)
    mask[1,2]=True
    assert probe.contaminated(mask)[0]
    d[2,2]=128
    on_grid=DonorSamples(d,0)
    mask[:]=False
    mask[2,2]=True
    assert not on_grid.contaminated(mask)[0] and tuple(on_grid.rgb(ramp)[0])==(50,50,50)


def illustration(path, inp, right, geometry, left_wet, right_wet, left_error, right_error, fid):
    p=geometry
    h,w=inp.shape[:2]
    margin=64
    middle=(p.x>=margin)&(p.x<w-margin)&(p.xr>=margin)&(p.xr<w-margin)&(p.y>=margin)&(p.y<h-margin)&(p.yr>=margin)&(p.yr<h-margin)
    sets=[left_wet&~right_wet&(right_error<left_error)&middle,left_wet&right_wet&middle]
    labels=["A  오른쪽은 깨끗하고 원본에 더 가까운 점","B  두 렌즈 모두 물방울에 닿는 점"]
    font=Path("C:/Windows/Fonts/malgun.ttf")
    big=ImageFont.truetype(str(font),23)
    small=ImageFont.truetype(str(font),16)
    sheet=Image.new("RGB",(900,650),"#f7f8f9")
    draw=ImageDraw.Draw(sheet)
    draw.text((18,10),"공개 시차가 있는 두 점에서 본 왼눈과 오른눈",font=big,fill="#142936")
    draw.text((18,49),f"{fid.split('_')[-1]}   ·   C07   ·   표시한 중심점의 8비트 RGB 오차",font=small,fill="#435665")
    chosen=[]
    for row,(eligible,title) in enumerate(zip(sets,labels)):
        ids=np.flatnonzero(eligible)
        if not ids.size:
            raise ValueError("Preselected scene lacks examples for the two specified cases")
        target=np.quantile(left_error[ids],.75)
        i=ids[np.argmin(np.abs(left_error[ids]-target))]
        coords=[(int(p.x[i]),int(p.y[i])),(int(np.rint(p.xr[i])),int(np.rint(p.yr[i])))]
        yy=88+row*278
        draw.text((18,yy),title,font=big,fill="#173c47")
        for col,((x,y),source,desc,value) in enumerate(zip(coords,[inp,right],["오염된 왼쪽","같은 배경 위치의 오른쪽"],[left_error[i],right_error[i]])):
            crop=Image.fromarray(source[y-margin:y+margin,x-margin:x+margin]).resize((180,180),Image.Resampling.NEAREST)
            cd=ImageDraw.Draw(crop)
            for x0,y0,x1,y1 in ((76,90,84,90),(96,90,104,90),(90,76,90,84),(90,96,90,104)):
                cd.line((x0,y0,x1,y1),fill="white",width=3)
                cd.line((x0,y0,x1,y1),fill="#a63263",width=1)
            xx=20+col*437
            sheet.paste(crop,(xx,yy+46))
            draw.text((xx+192,yy+92),desc,font=small,fill="#223a49")
            draw.text((xx+192,yy+126),f"중심 오차 {value/3:.2f}",font=small,fill="#223a49")
            draw.text((xx+192,yy+160),f"({x}, {y})",font=small,fill="#526571")
        chosen.append(dict(left_xy=list(coords[0]),right_xy=[float(p.xr[i]),float(p.yr[i])],
                           left_mae=float(left_error[i]/3),right_mae=float(right_error[i]/3),
                           eligible_points=int(ids.size)))
    sheet.save(path,quality=94,subsampling=0)
    return chosen


def summarize(rows):
    total=lambda key:sum(r[key] for r in rows)
    eligible=total("eligible")
    wet=total("gt_wet")
    inside=total("wet_in_bounds")
    return dict(cases=len(rows),gt_points=total("gt_points"),gt_wet=wet,
                projected_wet_in_bounds=inside,eligible=eligible,
                eligible_fraction_of_all_gt_wet=eligible/wet if wet else None,
                both_wet_fraction_in_bounds=total("both_wet")/inside if inside else None,
                closer_fraction_eligible=total("closer")/eligible if eligible else None,
                tied_fraction_eligible=total("ties")/eligible if eligible else None,
                inside_gain=mean(r["saved"]/(3*r["gt_wet"]) for r in rows if r["gt_wet"]) if wet else None,
                net_gain=mean(r["saved"]/(3*r["gt_points"]) for r in rows),
                ideal_two_colour_net=mean(r["positive_saved"]/(3*r["gt_points"]) for r in rows),
                clean_pair_error=mean(r["clean_view_error_sum"]/(3*r["in_bounds"]) for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=read_json(args.config)
    check_geometry()
    rows=[]
    example=None
    cpu_start,wall_start=time.process_time(),time.monotonic()
    for split,fid,manifest in selected(cfg):
        src=cell_dir(cfg,"mono",split,fid,"clean")
        meta=read_json(src/"mono.json")["files"]
        clean=checked_png(src/"input.png",meta["input.png"])
        clean_right=checked_png(src/"right.png",meta["right.png"])
        gt=checked_png(DATA/"disparity"/(fid+".png"),manifest["disparity_sha256"])[:,:cfg["width"]]
        geometries={dy:DonorSamples(gt,dy) for dy in (0,cfg["right_down_px"])}
        clear_rgb={dy:v.rgb(clean_right) for dy,v in geometries.items()}
        for condition in cases(cfg):
            wait_for_headroom(1.25)
            cp,wp=time.process_time(),time.monotonic()
            src=cell_dir(cfg,"mono",split,fid,condition)
            files=read_json(src/"mono.json")["files"]
            inp,right,ml,mr=[checked_png(src/file,files[file]) for file in ("input.png","right.png","mask.png","right-mask.png")]
            ml,mr=ml!=0,mr!=0
            for dy,g in geometries.items():
                target=clean[g.y,g.x]
                lmask=ml[g.y,g.x]
                left_error=error(inp[g.y,g.x],target)
                clear_error=error(clear_rgb[dy],target)
                right_errors={"clear":clear_error}
                if condition!="clean":
                    right_errors["dirty"]=error(g.rgb(right),target)
                for state,err in right_errors.items():
                    rmask=g.contaminated(mr) if state=="dirty" else np.zeros_like(lmask)
                    eligible=lmask&~rmask
                    savings=left_error-err
                    rows.append(dict(split=split,frame=fid,condition=condition,right=state,down_px=dy,
                        total_pixels=gt.size,gt_points=int(g.gt.sum()),in_bounds=len(g.x),gt_wet=int((g.gt&ml).sum()),
                        wet_in_bounds=int(lmask.sum()),both_wet=int((lmask&rmask).sum()),eligible=int(eligible.sum()),
                        closer=int(((savings>0)&eligible).sum()),ties=int(((savings==0)&eligible).sum()),
                        saved=int(savings[eligible].sum(dtype=np.int64)),
                        positive_saved=int(np.maximum(savings[lmask],0).sum(dtype=np.int64)),
                        clean_view_error_sum=int(clear_error.sum(dtype=np.int64))))
                    if (split=="test" and fid==cfg["frames"]["test"][3] and condition.startswith("c07")
                            and dy==cfg["right_down_px"] and state=="dirty"):
                        example=illustration(args.out.parent/"sparse-donors.jpg",inp,right,g,lmask,rmask,left_error,err,fid)
            time.sleep(max(0,(time.process_time()-cp)/.12-(time.monotonic()-wp)))
        print(split,fid,len(rows),flush=True)
    assert len(rows)==306 and example is not None
    groups={}
    for split in cfg["frames"]:
        for cond in ["all_wet",*cases(cfg)]:
            for state in (["clear"] if cond=="clean" else ["clear","dirty"]):
                for dy in (0,cfg["right_down_px"]):
                    subset=[r for r in rows if r["split"]==split and r["right"]==state and r["down_px"]==dy and
                            (r["condition"]==cond or (cond=="all_wet" and r["condition"]!="clean"))]
                    groups[f"{split}|{cond}|{state}|{dy:g}"]=summarize(subset)
    write_json(args.out,dict(groups=groups,records=rows,example=example,config_sha256=sha(args.config),
                             code_sha256=sha(Path(__file__)),cpu_seconds=time.process_time()-cpu_start,
                             wall_seconds=time.monotonic()-wall_start))


if __name__=="__main__":
    main()
