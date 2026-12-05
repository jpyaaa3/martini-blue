"""Post-hoc attribution for the worst mask-gated Yamashita loss among 48 cases."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sunny_matrix_io import ROOT, DATA, read_json, checked_png, write_json

out = ROOT/"logs/runs/sunny-c06-eye-audit"
rows = read_json(ROOT/"logs/runs/sunny-final-six-v1/matrix.json")
def loss(r):
    s=r["scores"]["yam"]
    return (s["output_abs_error_sum"]["inside"]-s["input_abs_error_sum"]["inside"])/(3*(s["wet_pixels"]+s["dry_pixels"]))
row=max(rows,key=loss)
fid,cond=row["frame"],row["condition"]
base=ROOT/"artifacts/runs/sunny-water-matrix-mono-v1/frames/test"/fid
def raw(c,n):
    return checked_png(base/c/n,read_json(base/c/"mono.json")["files"][n])
def saved(n):
    with Image.open(out/(n+".png")) as im: return np.array(im)
cv2.setNumThreads(1)
clean,left,right,rc=[raw(c,n) for c,n in (("clean","input.png"),(cond,"input.png"),(cond,"right.png"),("clean","right.png"))]
ml,mr=[raw(cond,n)!=0 for n in ("mask.png","right-mask.png")]
yam,fu=[checked_png(out/(n+".png"),row["files"][n]) for n in ("yam","fusion")]
disp=saved("disp").astype(np.float32)/256
h,w=disp.shape; y,x=np.indices((h,w),dtype=np.float32)
valid=(disp>0)&(x>=disp)
def projected(im,d):
    sh=cv2.warpAffine(im,np.float32([[1,0,0],[0,1,1.5]]),(w,h),borderMode=cv2.BORDER_REFLECT_101)
    return cv2.remap(sh,np.where((d>0)&(x>=d),x-d,-1),y,cv2.INTER_LINEAR)
warped=projected(right,disp); warped_clean=projected(rc,disp)
rw=projected(mr.astype(np.float32),disp)>0
assert np.array_equal(warped,saved("aligned"))
eye=saved("eye"); copied=eye==2; alpha=saved("alpha")/65535
assert np.array_equal(yam,np.where(copied[...,None],warped,left))
with (ROOT/"manifests/sunny-v1.csv").open() as f:
    meta=next(r for r in csv.DictReader(f) if r["frame_id"]==fid)
gt=checked_png(DATA/"disparity"/(fid+".png"),meta["disparity_sha256"])[:h,:w].astype(np.float32)/128
support=(gt>0)&(x>=gt)&valid
gt_clean=projected(rc,gt)
def err(im): return np.abs(im.astype(np.int16)-clean).sum(2,dtype=np.int32)
el,er,ec,eg,ey,ef=map(err,(left,warped,warped_clean,gt_clean,yam,fu))
def stats(sel):
    g=sel&support
    def avg(v,m):return float(v[m].mean()) if m.any() else None
    return dict(n=int(sel.sum()),left=avg(el/3,sel),yam=avg(ey/3,sel),fusion=avg(ef/3,sel),
        right=avg(er/3,sel&valid),clean_right=avg(ec/3,sel&valid),alpha=avg(alpha,sel),
        net_damage=int((ey-el)[sel].sum())/(3*ml.sum()),right_better=int((sel&valid&(er<el)).sum()),
        missed_gain=float(np.maximum(el-er,0)[sel&valid].sum())/(3*ml.sum()),
        gt_n=int(g.sum()),gt_off3=int((g&(np.abs(disp-gt)>3)).sum()),
        epe=avg(np.abs(disp-gt),g),sps_clean_on_gt=avg(ec/3,g),gt_clean_on_gt=avg(eg/3,g))
groups={"wet_right_copy":ml&copied&rw,"dry_right_copy":ml&copied&~rw,
        "left_with_dry_right":ml&~copied&valid&~rw,"left_with_wet_right":ml&~copied&valid&rw,
        "no_match":ml&~valid}
assert sum(int(s.sum()) for s in groups.values())==int(ml.sum())
summary={k:stats(s) for k,s in groups.items()}
picked=ml&copied
change=float((er-ec)[picked].sum())/(3*ml.sum())
summary["all_left_wet"]=stats(ml)
result=dict(frame=fid,condition=cond,groups=summary,wet_right_increment=change,
            clean_donor_residual=float((ec-el)[picked].sum())/(3*ml.sum()),crops=[])
assert abs(change+result["clean_donor_residual"]+row["scores"]["yam"]["inside_gain"])<1e-9
def best_crop(signal,sel):
    z=np.where(sel,signal,0)
    ii=np.pad(z.cumsum(0,dtype=np.int64).cumsum(1),((1,0),(1,0)))
    ww,hh=112,80
    a=(ii[hh:,ww:]-ii[:-hh,ww:]-ii[hh:,:-ww]+ii[:-hh,:-ww])[::4,::4]
    j,i=np.unravel_index(a.argmax(),a.shape)
    return int(i)*4,int(j)*4,ww,hh
specs=[("A","dry_right_copy",ey-el),("B","wet_right_copy",np.minimum(er-ec,ey-el)),("C","left_with_dry_right",np.maximum(el-er,0))]
font=ImageFont.truetype("C:/Windows/Fonts/malgun.ttf",17)
for tag,group,signal in specs:
    sel=groups[group]; u,v,ww,hh=best_crop(signal,sel)
    sl=np.s_[v:v+hh,u:u+ww]; subset=np.zeros_like(sel);subset[sl]=sel[sl]
    if not subset.any():continue
    info=stats(subset)
    sy,sx=np.nonzero(subset & (signal>0))
    near=(signal[sy,sx]>=np.quantile(signal[sy,sx],.75))
    sy,sx=sy[near],sx[near]
    j=np.argmin((sx-u-ww/2)**2+(sy-v-hh/2)**2)
    ix,iy=int(sx[j]),int(sy[j])
    point=dict(x=ix,y=iy,left=el[iy,ix]/3,right=er[iy,ix]/3,clean_right=ec[iy,ix]/3,
               yam=ey[iy,ix]/3,fusion=ef[iy,ix]/3,alpha=float(alpha[iy,ix]))
    result["crops"].append(dict(tag=tag,group=group,xywh=[u,v,ww,hh],point=point,**info))
    pics=[clean,left,warped_clean,warped,yam,fu]
    labs=["깨끗한 왼쪽","오염된 왼쪽","정렬된 깨끗한 오른쪽","정렬된 오염 오른쪽","야마시타","컨텍스트 퓨전"]
    sheet=Image.new("RGB",(3*264,2*222),"#17232b"); draw=ImageDraw.Draw(sheet)
    for i,(pic,lab) in enumerate(zip(pics,labs)):
        xx,yy=(i%3)*264,(i//3)*222
        draw.text((xx+4,yy+2),lab,font=font,fill="white")
        tile=Image.fromarray(pic[sl]).resize((260,186),Image.Resampling.NEAREST)
        marker=ImageDraw.Draw(tile)
        cx,cy=round((ix-u+.5)*260/ww),round((iy-v+.5)*186/hh)
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            seg=(cx+dx*5,cy+dy*5,cx+dx*11,cy+dy*11)
            marker.line(seg,fill="black",width=3)
            marker.line(seg,fill="#ffe34d",width=1)
        sheet.paste(tile,(xx+2,yy+30))
    sheet.save(out/(tag+".png"))
write_json(out/"diagnosis.json",result)
print(json.dumps(result,ensure_ascii=True))
