"""Sunny pilot: Yamashita et al. (2007), Sec. 6.1 with stereo registration."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from binocular_report import render
from road_drops import contaminate
from run_sunny_pair import read_png, ssim

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/DrivingStereo/Sunny"


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def restore(left, right, cfg, *, trace=None):
    """The only scene inputs available to inference are the two dirty RGBs."""
    a, b = gray(left), gray(right)
    n = cfg["disparities"]
    def match(first, second, minimum):
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=n,
            blockSize=5, P1=200, P2=800, uniquenessRatio=cfg.get("uniqueness",10), speckleWindowSize=cfg.get("speckle",60),
            speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return matcher.compute(first, second).astype(np.float32) / 16
    dl, dr = match(a, b, 0), match(b, a, 1-n)
    y, x = np.indices(a.shape, dtype=np.float32)
    xr = x - dl
    back = cv2.remap(dr, xr, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=-n)
    anchors = (dl >= 0) & (back > -n) & (xr >= 0) & (abs(dl+back) <= 1)
    # Bridge short gaps only between nearby anchors at compatible depths.
    bg = np.where(anchors, dl, np.nan)
    for row, line in enumerate(anchors):
        ids = np.flatnonzero(line)
        gaps = np.diff(ids)
        bridge = (gaps > 1) & (gaps <= cfg["max_gap"]) & (abs(np.diff(dl[row,ids])) <= 4)
        for lo, hi in zip(ids[:-1][bridge], ids[1:][bridge]):
            bg[row,lo:hi+1] = np.linspace(dl[row,lo],dl[row,hi],hi-lo+1)
    if trace is not None:
        trace.update(dl=dl, xr=xr, back=back, anchors=anchors, row=np.isfinite(bg) & (x >= bg))
    if 'surface' in cfg:
        from surface_pilot import extend_background
        bg = extend_background(bg, dl, anchors, cfg['surface'])
    valid = np.isfinite(bg) & (x >= bg)
    warp = cv2.remap(right, np.where(valid,x-bg,-1), y, cv2.INTER_LINEAR)
    output, eye = select_donor(left,warp,valid,anchors,cfg)
    return output, eye, bg, warp


def select_donor(left, warp, valid, anchors, cfg, *, trace=None):
    """Select left/right RGB after the disparity estimator has registered the pair."""
    a = gray(left)
    # Median camera offset, estimated on mutually consistent matches.
    b = gray(warp)
    delta = np.median(a[anchors].astype(float)-b[anchors]) if anchors.any() else 0
    b = np.clip(b.astype(float)+delta,0,255).astype(np.uint8)
    residual = cv2.absdiff(a,b)
    candidate = ((residual >= cfg["difference"]) & valid).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    candidate = cv2.morphologyEx(candidate,cv2.MORPH_OPEN,kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
    def variance3(im):
        v = im.astype(np.float32)
        return cv2.blur(v*v,(3,3))-cv2.blur(v,(3,3))**2
    va, vb = variance3(a), variance3(b)
    # 0 default left, 1 selected left, 2 selected right, 3 unavailable -> left.
    eye = np.where(valid,0,3).astype(np.uint8)
    for label,(u,v,w,h,area) in enumerate(stats[1:],1):
        if area < cfg["min_area"]:
            continue
        box = np.s_[v:v+h,u:u+w]
        region = labels[box] == label
        inner = cv2.erode(region.astype(np.uint8), np.ones((3,3),np.uint8),
                          borderType=cv2.BORDER_CONSTANT,borderValue=0)
        edge = region & (inner == 0)
        al, ar = a[box][region], b[box][region]
        vl, vr = al.var(), ar.var()
        if max(vl,vr) <= cfg["P"]:
            branch = "edge"
            dirty_left = va[box][edge].mean() > vb[box][edge].mean()
        elif min(vl,vr) > cfg["P"] and abs(vl-vr) > cfg["Q"]:
            branch = "texture"
            dirty_left = vl < vr
        else:
            ml, mr = al.mean(), ar.mean()
            branch = "bright" if ml+mr > cfg["R"] else "dark"
            dirty_left = ml > mr if ml+mr > cfg["R"] else ml < mr
        eye[box][region] = 2 if dirty_left else 1
        if trace is not None:
            trace["regions"][label] = dict(branch=branch, right=int(dirty_left),
                area=int(area), mean_l=float(al.mean()), mean_r=float(ar.mean()),
                var_l=float(vl), var_r=float(vr), edge_l=float(va[box][edge].mean()),
                edge_r=float(vb[box][edge].mean()))
    if trace is not None:
        trace.update(labels=labels, offset=float(delta))
    output = left.copy()
    output[eye==2] = warp[eye==2]
    return output, eye


def panel(images, labels, width=530):
    height = round(width*images[0].shape[0]/images[0].shape[1])
    sheet = Image.new("RGB",(3*width,2*(height+33)),"#17232b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for i,(array,title) in enumerate(zip(images,labels)):
        x, y = (i%3)*width,(i//3)*(height+33)
        draw.text((x+8,y+5),title,font=font,fill="white")
        sheet.paste(Image.fromarray(array).resize((width,height),Image.Resampling.LANCZOS),(x,y+33))
    return sheet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    frames = list(csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()))
    frames = [r for r in frames if r["pilot"]=="1" and r["split"]=="dev"]
    assert len(frames)==12
    records=[]
    overview=Image.new("RGB",(1200,12*140+42),"#17232b")
    draw=ImageDraw.Draw(overview)
    draw.text((8,8),"Sunny pilot  |  dirty left   /   eye selection   /   restored left",font=ImageFont.load_default(size=22))
    for index,row in enumerate(frames,1):
        fid=row["frame_id"]
        folder=args.out/f"{index:02d}"
        folder.mkdir(parents=True)
        def read(kind):
            return read_png(DATA/kind/(fid+".png"),row[kind+"_sha256"],rgb=kind!="disparity")
        clean=read("left")
        left, ml, sl=contaminate(clean,fid,side="L")
        right, mr, sr=contaminate(read("right"),fid,side="R")
        start=time.perf_counter()
        out, eye, bg, warp=restore(left,right,cfg)
        seconds=time.perf_counter()-start
        assert np.array_equal(out[eye!=2],left[eye!=2])
        width=left.shape[1]//4*4
        left,right,out,eye,bg,warp,clean,ml,mr=[arr[:,:width] for arr in
            (left,right,out,eye,bg,warp,clean,ml,mr)]
        swapped=eye==2
        record=dict(index=index,frame_id=fid,left_seed=sl["seed"],right_seed=sr["seed"],
                    left_mask_px=int(ml.sum()),right_mask_px=int(mr.sum()),pixels=ml.size,
                    right_used=int(swapped.sum()),left_hits=int((swapped&ml).sum()),
                    left_selected=int((eye==1).sum()),fallback=int((eye==3).sum()),seconds=seconds)
        for name,img in [("input",left),("restored",out)]:
            diff=(img.astype(np.float32)-clean)/255
            err=np.abs(diff).mean(2)
            record[name+"_inside"]=float(err[ml].mean())
            record[name+"_outside"]=float(err[~ml].mean())
            record[name+"_psnr"]=float(-10*np.log10(np.mean(diff**2)))
            record[name+"_ssim"]=ssim(img.astype(np.float32)/255,clean.astype(np.float32)/255)
        # Sparse GT is opened only after inference, for independent evaluation.
        gt=read("disparity")[:,:width].astype(float)/128
        if 'surface' in cfg:
            from surface_pilot import score_extension
            prior = ROOT / 'artifacts/runs/sunny-binocular12-20261204' / folder.name
            record.update(score_extension(prior,ml,left,right,clean,out,eye,bg,warp,gt))
        yy,xx=np.indices(gt.shape)
        donor=np.rint(xx-gt).astype(int)
        known=(gt>0)&(donor>=0)&(donor<width)
        r_dirty=mr[yy,donor.clip(0,width-1)]
        for name,mask in [("Lonly",ml&~r_dirty),("Ronly",~ml&r_dirty),("both",ml&r_dirty)]:
            record[name+"_known"]=int((known&mask).sum())
            record[name+"_right_used"]=int((known&mask&swapped).sum())
        measured=known&np.isfinite(bg)
        record["disp_count"]=int(measured.sum())
        record["disp_epe"]=float(abs(bg[measured]-gt[measured]).mean())
        overlay=left.copy()
        for code,color in [(1,(255,181,25)),(2,(0,225,203)),(3,(140,114,185))]:
            mask=eye==code
            overlay[mask]=.4*left[mask]+.6*np.array(color)
        for name,img in [("left",left),("right",right),("restored",out),("eye_codes",eye),
                         ("choice",overlay),("aligned_right",warp)]:
            Image.fromarray(img).save(folder/(name+".png"))
        render(folder, fid, folder/"comparison.jpg")
        # Zoom the tile with the largest total absolute output change, no GT selection.
        change=np.abs(out.astype(float)-left).mean(2)
        _,v,u=max((change[v:v+180,u:u+360].sum(),v,u) for v in range(0,621,90)
                  for u in range(0,width-359,180))
        zoom=[im[v:v+180,u:u+360] for im in [left,warp,overlay,out,clean,left]]
        zoom[-1]=np.minimum(np.abs(out.astype(float)-clean)*4,255).astype(np.uint8)[v:v+180,u:u+360]
        panel(zoom,["Dirty left","Aligned right","Eye selection","Restored left","Clean reference","Absolute output error x4"],360).save(folder/"detail.jpg",quality=94)
        record.update(crop_x=u,crop_y=v)
        for j,img in enumerate([left,overlay,out]):
            overview.paste(Image.fromarray(img).resize((300,136)),(75+j*380,42+(index-1)*140))
        draw.text((12,80+(index-1)*140),f"{index:02d}",font=ImageFont.load_default(size=20))
        records.append(record)
        print(index,fid,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
    overview.save(args.out/"overview.jpg",quality=92)
    keys=["input_inside","restored_inside","restored_outside","input_psnr","restored_psnr","input_ssim","restored_ssim"]
    summary={k:float(np.mean([r[k] for r in records])) for k in keys}
    for k in ["pixels","left_mask_px","right_mask_px","right_used","left_hits","left_selected","fallback","Lonly_known","Lonly_right_used","Ronly_known","Ronly_right_used","both_known","both_right_used"]:
        summary[k]=sum(r[k] for r in records)
    summary.update(improved=sum(r["restored_inside"]<r["input_inside"] for r in records),
                   opencv=cv2.__version__,numpy=np.__version__,frames=len(records))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    main()
