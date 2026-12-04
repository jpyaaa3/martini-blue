"""Evaluate the original TTIC SPS-Stereo demo executable via WSL on Sunny."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from ablate_filters import REGIONS
from sunny_binocular import ROOT,DATA,restore
from run_sunny_pair import read_png,projection_scale


def linux(path):
    p=path.resolve()
    return "/mnt/"+p.drive[0].lower()+"/"+"/".join(p.parts[1:])


def sheet(path,images,labels,box,start,outline_from=2):
    h,w=images[0][box].shape[:2]
    tw=640
    th=round(tw*h/w)
    canvas=Image.new("RGB",(2*tw,3*(th+32)),"#17232b")
    draw=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(images,labels)):
        tile=Image.fromarray(im[box]).resize((tw,th),Image.Resampling.LANCZOS)
        if w==1756 and i>=outline_from:
            ImageDraw.Draw(tile).rectangle((round(start*tw/w),0,tw-1,th-1),outline="red",width=2)
        x,y=i%2*tw,i//2*(th+32)
        draw.text((x+6,y+4),label,font=ImageFont.load_default(size=18),fill="white")
        canvas.paste(tile,(x,y+32))
    canvas.save(path,quality=94,subsampling=0)


def main():
    p=argparse.ArgumentParser()
    for name in ("config","out","binary","archive"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    digest=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest(args.archive)=="2702e4d47f8a2358d7934f546d07897d7aedb7bc75c69db982dcc4f01b87ef11"
    report=args.out/"report";report.mkdir(parents=True)
    rows=list(csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()))
    pilot=[r for r in rows if r["split"]=="dev" and r["pilot"]=="1"]
    target=next(csv.DictReader((ROOT/"logs/runs/sunny-vertical-dev75-v1/frames.csv").open()))["frame"]
    extra=next(r for r in rows if r["frame_id"]==target)
    assert len(pilot)==12 and extra not in pilot
    records=[]
    totals=defaultdict(Counter)
    for idx,r in enumerate(pilot+[extra],1):
        fid=r["frame_id"]
        label=f"{idx:02d}" if idx<=12 else "circled"
        folder=args.out/label;folder.mkdir()
        a,b=[read_png(DATA/k/(fid+".png"),r[k+"_sha256"],rgb=True) for k in ("left","right")]
        h,w=a.shape[:2]
        v=cv2.warpAffine(b,np.float32([[1,0,0],[0,1,1.5]]),(w,h),borderMode=cv2.BORDER_REFLECT_101)
        Image.fromarray(v).save(folder/"right.png")
        subprocess.run(["wsl","-d","Ubuntu-22.04","--cd",linux(folder),"--",linux(args.binary),
                        linux(DATA/"left"/(fid+".png")),"right.png"],check=True)
        raw=cv2.imread(str(folder/(fid+"_left_disparity.png")),cv2.IMREAD_UNCHANGED)
        assert raw.shape==(h,w) and raw.dtype==np.uint16
        ds=raw.astype(np.float32)/256
        y,x=np.indices((h,w),dtype=np.float32)
        valid=(raw>0)&(x>=ds)
        warp=cv2.remap(v,np.where(valid,x-ds,-1),y,cv2.INTER_LINEAR)
        _,eye,db,oldwarp=restore(a,v,cfg)
        base=eye!=3
        gt=read_png(DATA/"disparity"/(fid+".png"),r["disparity_sha256"]).astype(float)/128
        known=gt>0
        good=valid & (abs(ds-gt)<=2)
        oldgood=base & (abs(db-gt)<=2)
        for name in (["center"] if idx<=12 else ["tree","road"]):
            box=REGIONS[name]
            masks=dict(known=known,base=base,sps=valid,base_measured=base&known,sps_measured=valid&known,
                       base_good=oldgood&known,sps_good=good&known,new_valid=~base&valid,
                       new_tested=~base&valid&known,new_good=~base&good&known,
                       gain_good=~oldgood&good&known,lost_good=oldgood&~good&known)
            count={k:int(m[box].sum()) for k,m in masks.items()}
            count.update(pixels=gt[box].size,base_err=float(abs(db[box]-gt[box])[(base&known)[box]].sum()),
                         sps_err=float(abs(ds[box]-gt[box])[(valid&known)[box]].sum()))
            assert count["sps_good"]-count["base_good"]==count["gain_good"]-count["lost_good"]
            records.append(dict(frame=fid,region=name,**count));totals[name].update(count)
        overlays=[]
        for reg,ok,isgood in [(oldwarp,base,oldgood),(warp,valid,good)]:
            im=reg.copy()
            im[known&ok&isgood]=(20,245,100)
            im[known&ok&~isgood]=(255,25,180)
            overlays.append(im)
        images=[a,b,oldwarp,warp,*overlays]
        titles=["Clean left","Clean right","Aligned right | previous","Aligned right | author SPS",
                "Previous | green <=2px, pink >2px","SPS | green <=2px, pink >2px"]
        start=int(np.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20))
        sheet(report/(label+".jpg"),images,titles,np.s_[:,:1756],start)
        if label=="circled":
            for region in ("tree","road"):
                sheet(report/(region+".jpg"),images,titles,REGIONS[region],start)
        print(label,fid,flush=True)
    with (args.out/"frames.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=records[0]);wr.writeheader();wr.writerows(records)
    (args.out/"summary.json").write_text(json.dumps(dict(totals),indent=2))
    (args.out/"provenance.json").write_text(json.dumps(dict(url="https://home.ttic.edu/~dmcallester/SPS/spsstereo.zip",
        archive_sha256=digest(args.archive),binary_sha256=digest(args.binary),
        build="g++ -O3 -msse4.2 -Ideps/usr/include spsstereo/*.cpp -l:libpng16.so.16 -o spsbin",
        compiler=subprocess.check_output(["wsl","-d","Ubuntu-22.04","--","g++","-dumpfullversion"],text=True).strip()),indent=2))


if __name__=="__main__":
    main()
