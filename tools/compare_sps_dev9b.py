"""Native left-output SPS comparison on the exact frozen dev9b interventions."""
import csv
import hashlib
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from material_eye_swap import ROOT, DATA, render, crop, read_png
from stereo_fusion import restore_pair
from sunny_binocular import select_donor


def main():
    runs=ROOT/"logs/runs"
    prior=json.loads((runs/"sunny-frozen-water-dev9b-v1/results.json").read_text())
    ids=list(dict.fromkeys(r["frame"] for r in prior["records"]))
    assert len(ids)==9
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        manifest={r["frame_id"]:r for r in csv.DictReader(f)}
    out=runs/"sunny-sps-fusion-dev9b-v1"
    out.mkdir(exist_ok=True)
    binary=ROOT/"artifacts/upstream/sps-2702e4d4/spsbin"
    prov=json.loads((runs/"sunny-sps-author12-v1/provenance.json").read_text())
    assert hashlib.sha256(binary.read_bytes()).hexdigest()==prov["binary_sha256"]
    cfg=json.loads((ROOT/"configs/sunny_surface_v1.json").read_text(encoding="utf-8-sig"))
    rows=[]
    for index,fid in enumerate(ids):
        meta=manifest[fid]
        clean=[read_png(DATA/k/(fid+".png"),meta[k+"_sha256"],rgb=True) for k in ("left","right")]
        gt=read_png(DATA/"disparity"/(fid+".png"),meta["disparity_sha256"]).astype(float)/128
        h,w=gt.shape
        c=(round(w*.55),round(h*.64))
        sample=crop(gt,c,24)
        centers=[c,(round(c[0]-float(np.median(sample[sample>0]))),c[1]-1)]
        for wet in (-1,0,1):
            path=out/f"{index+1:02}-{wet}.json"
            if path.exists():
                rows.extend(json.loads(path.read_text()))
                continue
            a,b=clean
            mask=np.zeros(gt.shape,bool)
            if wet==0:
                a,mask=render(a,c,"water")
            if wet==1:
                b,_=render(b,centers[1],"water")
            fusion,_,warp,valid,_=restore_pair(a,b,binary,return_geometry=True)
            yam,_=select_donor(a,warp,valid,valid,cfg)
            half=np.where(valid[...,None],cv2.addWeighted(a,.5,warp,.5,0),a)
            images=[a,half,yam,fusion]
            if index==0:
                tiles=[clean[0],a,warp,half,yam,fusion]
                labels=["Clean left","Observed left","Aligned right","50:50","Yamashita","Context fusion"]
                fig=Image.new("RGB",(600,428),"#15232a")
                draw=ImageDraw.Draw(fig)
                for j,(im,label) in enumerate(zip(tiles,labels)):
                    x,y=j%3*200,j//3*214
                    draw.text((x+3,y+2),label)
                    fig.paste(Image.fromarray(crop(im,c,48)).resize((194,194),Image.Resampling.NEAREST),(x,y+17))
                fig.save(out/f"first-{wet}.png")
            records=[]
            for scope,roi in (("local",np.s_[c[1]-48:c[1]+49,c[0]-48:c[0]+49]),("frame",np.s_[:,:1756])):
                inside=mask[roi]
                for method,img in zip(("input","half","yam","fusion"),images):
                    err=np.abs(img[roi].astype(np.int16)-clean[0][roi]).mean(axis=2)
                    records.append(dict(frame=fid,wet=wet,method=method,scope=scope,nin=int(inside.sum()),
                        nout=int((~inside).sum()),ein=float(err[inside].sum()),eout=float(err[~inside].sum())))
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(records))
            tmp.replace(path)
            rows.extend(records)
            print(index+1,wet,flush=True)
    assert len(rows)==216
    summary=[]
    for scope in ("local","frame"):
        for conditions in ((0,1),(-1,), (0,), (1,)):
            for method in ("input","half","yam","fusion"):
                def subset(m):
                    return [r for r in rows if r["scope"]==scope and r["wet"] in conditions and r["method"]==m]
                part=subset(method)
                base=subset("input")
                def total(key):
                    return sum(r[key] for r in part)
                ref=sum(r["ein"] for r in base)
                gain=ref-total("ein")
                net=gain-total("eout")
                def per_scene(m):
                    return np.array([sum(r["ein"]+r["eout"] for r in subset(m) if r["frame"]==fid) for fid in ids])
                scores=per_scene(method)
                summary.append(dict(scope=scope,conditions=list(conditions),method=method,
                    recovery=100*gain/ref if ref else None, inside_gain=gain/total("nin") if total("nin") else None,
                    clean_damage=total("eout")/total("nout"),net=net/(total("nin")+total("nout")),
                    beats_input=int((scores<per_scene("input")).sum()),beats_half=int((scores<per_scene("half")).sum())))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps([r for r in summary if r["scope"]=="local" and r["conditions"] in ([0,1],[-1])]))


if __name__=="__main__":
    main()
