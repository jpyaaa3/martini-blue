"""Audit the fixed clean stereo pipeline by region, rejection stage and recovery."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sunny_binocular import DATA, ROOT, gray, restore
from run_sunny_pair import read_png, projection_scale


def alternate(a,b, uniqueness, speckle):
    return cv2.StereoSGBM_create(minDisparity=0,numDisparities=256,blockSize=5,
        P1=200,P2=800,uniquenessRatio=uniqueness,speckleWindowSize=speckle,
        speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY).compute(a,b)>=0


def draw_map(photo, masks, colors):
    out=photo.copy()
    for mask,color in zip(masks,colors):
        out[mask]=.3*photo[mask]+.7*np.array(color)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    prior=ROOT/"artifacts/runs/sunny-clean-overlap12-v1"
    frames=[r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open())
            if r["split"]=="dev" and r["pilot"]=="1"]
    assert len(frames)==12
    records=[]
    dys=[]
    report=args.out/"report"
    report.mkdir(parents=True)
    for i,r in enumerate(frames,1):
        fid=r["frame_id"]
        a,b=[read_png(DATA/side/(fid+".png"),r[side+"_sha256"],rgb=True) for side in ("left","right")]
        trace={}
        _,eye,_,warped=restore(a,b,cfg,trace=trace)
        w=a.shape[1]//4*4
        x=np.arange(w)[None,:]
        left=trace["dl"][:,:w]>=0
        xr=trace["xr"][:,:w]
        inside=(xr>=0)&(xr<=a.shape[1]-1)
        reverse=trace["back"][:,:w]>-cfg["disparities"]
        anchor=trace["anchors"][:,:w]
        row=trace["row"][:,:w]
        final=eye[:,:w]!=3
        assert np.array_equal(final,np.asarray(Image.open(prior/f"{i:02d}"/"eye_codes.png"))!=3)
        assert np.all(~anchor|row) and np.all(~row|final)
        start=int(np.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20))
        center=(x>=256)&(x<w-256)
        rect=x>=start
        areas={"left":(x>=start)&(x<256),"center":center,"right":x>=w-256,"rect":rect}
        reasons=[~left,left&~inside,left&inside&~reverse,left&inside&reverse&~anchor]
        assert np.array_equal(np.logical_or.reduce(reasons),~anchor)
        g,h=gray(a),gray(b)
        no_speckle=alternate(g,h,10,0)[:,:w]
        relaxed=alternate(g,h,0,0)[:,:w]
        # Independent sparse image check: no horizontal-row constraint in matching.
        sift=cv2.SIFT_create(nfeatures=4000)
        ka,da=sift.detectAndCompute(g,None)
        kb,db=sift.detectAndCompute(h,None)
        matcher=cv2.BFMatcher()
        def ratio(src,dst):
            return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(src,dst,k=2)
                    if m.distance<.75*n.distance}
        fwd,rev=ratio(da,db),ratio(db,da)
        dy=[]
        for u,v in fwd.items():
            px,py=ka[u].pt
            qx,qy=kb[v].pt
            if rev.get(v)==u and 256<=px<w-256 and 0<=px-qx<256:
                dy.append(qy-py)
        dys.extend(dy)
        counts=dict(left_raw=left,in_bounds=left&inside,has_reverse=left&inside&reverse,
                    anchors=anchor,after_row=row,final=final,final_missing=~final,
                    raw_failure=reasons[0],outside=reasons[1],no_reverse=reasons[2],
                    inconsistent=reasons[3],row_gains=row&~anchor,triangle_gains=final&~row,
                    no_speckle_raw=no_speckle,relaxed_raw=relaxed)
        for zone,mask in areas.items():
            records.append(dict(frame=fid,zone=zone,pixels=int(np.broadcast_to(mask,left.shape).sum()),
                                **{k:int((v&mask).sum()) for k,v in counts.items()}))
        cols=[(215,67,184),(254,64,50),(255,172,40),(0,188,255)]
        pic=a[:,:w]
        pics=[pic,warped[:,:w],draw_map(pic,[rect&~center&~final,center&~final],[(158,123,255),(251,186,48)]),
              draw_map(pic,[m&center for m in reasons],cols),
              draw_map(pic,[(row&~anchor)&rect,(final&~row)&rect],[(56,210,105),(47,172,250)]),
              draw_map(pic,[m&center&~final for m in reasons],cols)]
        titles=["Clean left | 20 m overlap in red","Clean right aligned to left | black = no donor",
                "Final holes | purple: side bands, gold: center","Center before fill | pink: left invalid, amber: right invalid, cyan: round-trip",
                "Recovered | green: row interpolation, blue: triangle","Center still missing | same rejection colors"]
        sheet=Image.new("RGB",(1600,3*400),"#17232b")
        draw=ImageDraw.Draw(sheet)
        for j,(pic,title) in enumerate(zip(pics,titles)):
            tile=Image.fromarray(pic).resize((800,364),Image.Resampling.LANCZOS)
            ImageDraw.Draw(tile).rectangle((round(start*800/w),0,799,363),outline="red",width=2)
            xx,yy=j%2*800,j//2*400
            draw.text((xx+7,yy+4),title,font=ImageFont.load_default(size=17),fill="white")
            sheet.paste(tile,(xx,yy+36))
        sheet.save(report/f"{i:02d}.jpg",quality=93)
        print(i,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    summary={z:{k:sum(r[k] for r in records if r["zone"]==z) for k in records[0] if k not in ("frame","zone")} for z in areas}
    dy=np.array(dys)
    summary["sparse_check"]=dict(matches=len(dys),median_dy=float(np.median(dy)),
                median_abs_dy=float(np.median(abs(dy))),within_1px=float(np.mean(abs(dy)<=1)))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
