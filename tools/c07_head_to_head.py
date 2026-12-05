"""C07 paired pilot. Supply the pinned OpenCV Zoo YOLOX directory as argv[1]."""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity,peak_signal_noise_ratio
from deraindrop import generate as renderer
from deraindrop.predict import load_model,restore_rgb
from score_yolo_lines import objects,match,lines,measure
from sunny_binocular import ROOT,DATA,select_donor
from run_sunny_pair import read_png
from stereo_fusion import restore_pair


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    zoo=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(zoo))
    import demo
    cv.setNumThreads(3)
    torch.set_num_threads(4)
    model=load_model(device="cuda")
    detector=demo.YoloX(str(zoo/"weights.onnx"),confThreshold=.5,nmsThreshold=.5)
    assert sha(zoo/"weights.onnx")=="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
    runs=ROOT/"logs/runs"
    out=runs/"sunny-c07-head-to-head-v1"
    out.mkdir(exist_ok=True)
    binary=ROOT/"artifacts/upstream/sps-2702e4d4/spsbin"
    assert sha(binary)==json.loads((runs/"sunny-sps-author12-v1/provenance.json").read_text())["binary_sha256"]
    opts=json.loads((ROOT/"configs/sunny_surface_v1.json").read_text(encoding="utf-8-sig"))
    cfg=json.loads(next(Path(renderer.__file__).parent.glob("c07*.json")).read_text())
    prior=[r for r in json.loads((runs/"sunny-yolo-lines-dev3-v1/results.json").read_text())["records"] if r["condition"]==cfg["id"]]
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        manifest={r["frame_id"]:r for r in csv.DictReader(f)}
    rows=[]
    for i,old in enumerate(prior):
        fid=old["frame"]
        folder=out/f"{i+1:02}"
        checkpoint=folder/"scores.json"
        if checkpoint.exists():
            cached=json.loads(checkpoint.read_text())
            assert len(cached)==8 and all(r["frame"]==fid for r in cached)
            for r in cached:
                filename=r["method"] if r["right"]=="gan" else r["right"]+"-"+r["method"]
                assert sha(folder/(filename+".png"))==r["sha256"]
            rows.extend(cached)
            continue
        meta=manifest[fid]

        folder.mkdir(exist_ok=True)
        left,right=[read_png(DATA/k/(fid+".png"),meta[k+"_sha256"],rgb=True) for k in ("left","right")]
        a,mask,_,_=renderer.generate(left,cfg,fid,"L",0)
        dirty,_,_,_=renderer.generate(right,cfg,fid,"R",0)
        h,w=a.shape[:2]
        clean=left[:h,:w]
        clean_right=right[:h,:w]
        images={"input":a,"right_dirty":dirty}
        for name,im in images.items():
            Image.fromarray(im).save(folder/(name+".png"))
        a,dirty=[np.array(Image.open(folder/(name+".png"))) for name in images]
        clean_boxes=objects(clean,detector,demo)
        clean_lines=lines(clean)
        baseline={p for p,_ in match(clean_boxes,objects(a,detector,demo))}
        assert baseline=={p for p,_ in old["matched"]}
        yt=cv.cvtColor(clean,cv.COLOR_RGB2YCrCb)[:,:,0]
        for name in ("gan","clear","dirty"):
            if name=="gan":
                torch.cuda.synchronize()
                t=time.perf_counter()
                gan=restore_rgb(model,a)
                torch.cuda.synchronize()
                seconds=time.perf_counter()-t
                group={"input":a,"gan":gan}
            else:
                b=clean_right if name=="clear" else dirty
                t=time.perf_counter()
                fusion,_,warp,valid,_=restore_pair(a,b,binary,return_geometry=True)
                seconds=time.perf_counter()-t
                if i==1 and name=="dirty":
                    from sps_pilot import sheet
                    from run_sunny_pair import projection_scale
                    import math
                    edge=math.ceil(projection_scale(DATA/"calibration"/(fid.split("_")[0]+".txt"))/20)
                    sheet(out/"second-stereo.jpg",[clean,clean_right,a,b,warp,fusion],["Clean left","Clean right","Wet left","Wet right","Aligned right / 20 m overlap","Context fusion / 20 m overlap"],np.s_[:,:],edge,outline_from=4)
                yam,_=select_donor(a,warp,valid,valid,opts)
                half=np.where(valid[...,None],cv.addWeighted(a,.5,warp,.5,0),a)
                group={"half":half,"yam":yam,"fusion":fusion}
            for method,value in group.items():
                path=folder/(method+".png" if name=="gan" else name+"-"+method+".png")
                if method!="input":
                    Image.fromarray(value).save(path)
                image=np.array(Image.open(path))
                assert np.array_equal(value,image)
                e=np.abs(image.astype(int)-clean).mean(2)
                yp=cv.cvtColor(image,cv.COLOR_RGB2YCrCb)[:,:,0]
                boxes=objects(image,detector,demo)
                pairs=match(clean_boxes,boxes)
                kept={p for p,_ in pairs}
                new=[b["cls"] for j,b in enumerate(boxes) if j not in {q for _,q in pairs}]
                m,*_=measure(clean_lines,lines(image),mask)
                rec=dict(frame=fid,right=name,method=method,inside=float(e[mask].mean()),outside=float(e[~mask].mean()),
                         full=float(e.mean()),psnr=peak_signal_noise_ratio(yt,yp),ssim=structural_similarity(yt,yp),
                         kept=len(kept),recovered=sorted(kept-baseline),lost=sorted(baseline-kept),new=new,
                         recovered_classes=[clean_boxes[j]["cls"] for j in sorted(kept-baseline)],
                         kept_ids=sorted(kept),boxes=boxes,broken=m["broken"],rim=m["rim"],sha256=sha(path),
                         input_sha256=sha(folder/"input.png"),elapsed_seconds=seconds if method in ("gan","fusion") else None)
                if method=="input": rec["baseline_recheck"]={k:m[k]-old["lines"][k] for k in m}
                rows.append(rec)
            print(i+1,name,flush=True)
        (folder/"scores.json").write_text(json.dumps([r for r in rows if r["frame"]==fid],indent=2))
    assert len(rows)==24
    result={}
    for r in rows:
        key=r["right"]+"-"+r["method"]
        group=[v for v in rows if (v["right"],v["method"])==(r["right"],r["method"])]
        result[key]={k:float(np.mean([v[k] for v in group])) for k in ("inside","outside","full","psnr","ssim")}
        result[key].update({k:sum(v[k] for v in group) for k in ("kept","broken","rim")})
        result[key].update({k:sum(len(v[k]) for v in group) for k in ("recovered","lost","new")})
    (out/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__":
    main()
