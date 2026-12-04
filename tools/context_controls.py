"""Score clean pilot controls and the previously identified sky region."""
import csv
import json
import numpy as np
import cv2
from PIL import Image
from sunny_binocular import ROOT,DATA,select_donor
from stereo_fusion import fuse
from audit_wet_choice import sheet, shifted
from road_drops import contaminate

def main():
    dst=ROOT/"logs/runs/sunny-context12-v1"
    cfg=json.loads((ROOT/"configs/sunny_surface_v1.json").read_text())
    frames=[r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open()) if r["split"]=="dev" and r["pilot"]=="1"]
    clean_rows=[]
    donor_rows=[]
    for i,row in enumerate(frames,1):
        fid=row["frame_id"]
        folder=ROOT/"artifacts/runs/sunny-sps-author12-v1"/f"{i:02}"
        raw=np.array(Image.open(folder/(fid+"_left_disparity.png")))
        a=np.array(Image.open(DATA/"left"/(fid+".png")))
        b=np.array(Image.open(folder/"right.png"))
        y,x=np.indices(raw.shape,dtype=np.float32)
        xr=x-raw.astype(np.float32)/256
        valid=(raw>0)&(xr>=0)
        warp=cv2.remap(b,np.where(valid,xr,-1),y,cv2.INTER_LINEAR)
        out,alpha=fuse(a,warp,valid)
        old,_=select_donor(a,warp,valid,valid,cfg)
        clean_rows.append({k:float(np.abs(im[:,:1756].astype(np.int16)-a[:,:1756]).mean()/255) for k,im in [("fusion",out),("yamashita",old)]})
        frozen=ROOT/"artifacts/runs/sunny-wet-sps12-v1"/f"{i:02}"
        def read(name):
            return np.array(Image.open(frozen/(name+".png")))
        wet,donor,raw=map(read,["wet","aligned_right","wet_left_disparity"])
        valid=(raw>0)&(raw.astype(np.float32)/256<=x)
        result,alpha=fuse(wet,donor,valid)
        native=np.array(Image.open(DATA/"right"/(fid+".png")))
        _,lm,_=contaminate(a,fid,side="L")
        _,rm,_=contaminate(native,fid,side="R")
        xr=np.where(valid,x-raw.astype(np.float32)/256,-1)
        def remap(img):
            return cv2.remap(shifted(img),xr,y,cv2.INTER_LINEAR)
        rmask=remap(rm.astype(np.float32))>0
        clean_donor=remap(native)
        base=wet.astype(np.float32)
        shift=np.median((base-donor.astype(np.float32))[valid],axis=0)
        counter=np.rint(base+alpha[:,:,None]*(np.clip(clean_donor.astype(np.float32)+shift,0,255)-base)).astype(np.uint8)
        old=read("restored")
        eye=read("eye_codes")
        old_counter=np.where((eye==2)[:,:,None],clean_donor,wet)
        roi=x<1756
        def err(img):
            return np.abs(img.astype(np.int16)-a).sum(2)
        row={}
        for method,im,without in [("fusion",result,counter),("yamashita",old,old_counter)]:
            row[method]=dict(improved=int((roi&lm&~rmask&(err(im)<err(wet))).sum()),
                harm=int((roi&~lm&rmask&(err(im)>err(without))).sum()),
                added_error=float(np.maximum(err(im)-err(without),0)[roi&~lm&rmask].sum()/765))
        donor_rows.append(row)
        if i!=1:
            continue
        tr={"regions":{}}
        old,_=select_donor(wet,donor,valid,valid,cfg,trace=tr)
        meta=json.loads((ROOT/"logs/runs/sunny-wet-choice12-v1/summary.json").read_text())["sky"]
        region=tr["labels"]==meta["label"]
        sky={k:float(np.abs(im[region].astype(np.int16)-a[region]).mean()/255) for k,im in [("input",wet),("yamashita",old),("fusion",result)]}
        box=np.s_[meta["y"]:meta["y"]+128,meta["x"]:meta["x"]+256]
        sheet(dst/"sky.jpg",[(name,img[box]) for name,img in [("Clean left",a),("Wet left",wet),("Aligned wet right",donor),("Yamashita",old),("Donor weight",np.repeat((alpha*255).astype(np.uint8)[:,:,None],3,axis=2)),("Context fusion",result)]],400)
    (dst/"controls.json").write_text(json.dumps(dict(clean_frames=clean_rows,donor_frames=donor_rows,sky=sky),indent=2))

if __name__=="__main__":
    main()
