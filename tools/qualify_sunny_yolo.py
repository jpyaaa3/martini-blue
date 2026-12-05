"""Check actual OpenCL execution and CPU-box equivalence before reusing Sunny detections."""
import argparse
import os
import re
import sys
import time
from pathlib import Path

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__=="__main__":
    limit_cpu()
    wait_for_headroom(1.8)

os.environ.setdefault("OPENCV_OPENCL_DEVICE","NVIDIA:GPU:")
os.environ.setdefault("OPENCV_DNN_OPENCL_ALLOW_ALL_DEVICES","1")
import cv2
import numpy as np
from score_yolo_lines import match, objects
from sunny_matrix_io import ROOT, cases, cell_dir, checked_png, read_json, selected, sha, write_json


def setup(zoo,cfg):
    zoo=zoo.resolve()
    if (sha(zoo/"weights.onnx")!=cfg["sources"]["yolo_weights"] or
        (zoo/"commit.txt").read_text(encoding="utf-8-sig").strip()!=cfg["sources"]["yolo_commit"]):
        raise ValueError("YOLO model or OpenCV Zoo revision changed")
    sys.path.insert(0,str(zoo))
    import demo
    cv2.setNumThreads(1)
    return demo


def network(zoo,demo,target):
    return demo.YoloX(str(zoo/"weights.onnx"),confThreshold=.5,nmsThreshold=.5,
                      backendId=cv2.dnn.DNN_BACKEND_OPENCV,targetId=target)


def source_cases(cfg,previous):
    for i,fid in enumerate(cfg["frames"]["dev"],1):
        for c in cases(cfg):
            folder=cell_dir(cfg,"mono","dev",fid,c)
            stored=(previous[fid,cfg["conditions"][0]]["clean_boxes"] if c=="clean"
                    else previous[fid,c]["wet_boxes"])
            yield folder/"input.png",read_json(folder/"mono.json")["files"]["input.png"],stored
        old=ROOT/"logs/runs/sunny-c07-head-to-head-v1"/f"{i:02}"
        for row in read_json(old/"scores.json"):
            if row["method"]=="input":
                continue
            key=row["method"] if row["right"]=="gan" else row["right"]+"-"+row["method"]
            yield old/(key+".png"),row["sha256"],row["boxes"]


def check_boxes(reference,current,audit):
    pairs=match(reference,current)
    if len(pairs)!=len(reference) or len(pairs)!=len(current):
        raise ValueError("CPU comparison changed a class, detection count or box match")
    for i,j in pairs:
        d=float(np.max(np.abs(np.subtract(reference[i]["xy"],current[j]["xy"]))))
        conf=abs(reference[i]["score"]-current[j]["score"])
        audit["max_box_coordinate_error"]=max(audit["max_box_coordinate_error"],d)
        audit["max_confidence_error"]=max(audit["max_confidence_error"],conf)
        if d>1 or conf>.005:
            raise ValueError("Frozen CPU comparisons exceeded 1 pixel or 0.005 confidence")


def pace(cpu0,wall0):
    time.sleep(max(0,(time.process_time()-cpu0)/.18-(time.monotonic()-wall0)))


def qualify(cfg,zoo,demo,previous):
    name=cv2.ocl.Device_getDefault().name()
    audit=dict(qualified=False,device=name,opencv=cv2.__version__,qualifiers=0,
               max_box_coordinate_error=0.0,max_confidence_error=0.0,backend="OpenCV DNN OpenCL FP32",
               library_sha256={k:sha(zoo/k) for k in ("weights.onnx","demo.py","yolox.py")},
               qualifier_sha256=sha(Path(__file__)),allow_all_devices=os.environ.get("OPENCV_DNN_OPENCL_ALLOW_ALL_DEVICES"))
    cached={}
    try:
        target=cv2.dnn.DNN_TARGET_OPENCL
        if target not in cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_OPENCV) or "NVIDIA" not in name:
            raise ValueError("Requested NVIDIA OpenCL FP32 target is unavailable")
        cv2.ocl.setUseOpenCL(True)
        candidate=network(zoo,demo,target)
        for path,digest,reference in source_cases(cfg,previous):
            wait_for_headroom(1.25)
            cpu0,wall0=time.process_time(),time.monotonic()
            current=objects(checked_png(path,digest),candidate,demo)
            if audit["qualifiers"]==0:
                graph=candidate.net.dump()
                tags=re.findall(r"OCV/(?:OCL(?:_FP16)?|CPU)",graph)
                audit["graph_targets"]={tag:tags.count(tag) for tag in sorted(set(tags))}
                if "OCV/OCL" not in tags:
                    audit["graph_sample"]=graph[:1600]
                    raise ValueError("The executed graph did not report any OCV/OCL layers")
            check_boxes(reference,current,audit)
            cached[digest]=current
            audit["qualifiers"]+=1
            pace(cpu0,wall0)
        audit["qualified"]=True
        return candidate,audit,cached
    except (cv2.error,ValueError) as exc:
        audit["reason"]=str(exc)
        return None,audit,{}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--zoo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=read_json(args.config)
    zoo=args.zoo.resolve()
    demo=setup(zoo,cfg)
    previous=read_json(ROOT/"logs/runs/sunny-yolo-lines-dev3-v1/results.json")["records"]
    lookup={(r["frame"],r["condition"]):r for r in previous}
    cpu0,wall0=time.process_time(),time.monotonic()
    model,audit,cache=qualify(cfg,zoo,demo,lookup)
    audit["config_sha256"]=sha(args.config)
    write_json(args.out.parent/"qualification.json",audit)
    if model is None:
        print("OpenCL qualification failed:",audit["reason"],flush=True)
        return
    print("OpenCL qualified",audit["qualifiers"],audit["graph_targets"],flush=True)
    records=[]
    for split,fid,_ in selected(cfg):
        inputs={}
        for condition in cases(cfg):
            wait_for_headroom(1.25)
            cp,wp=time.process_time(),time.monotonic()
            folder=cell_dir(cfg,"mono",split,fid,condition)
            files=read_json(folder/"mono.json")["files"]
            for name in ("input","gan"):
                digest=files[name+".png"]
                if digest not in cache:
                    cache[digest]=objects(checked_png(folder/(name+".png"),digest),model,demo)
                inputs[condition,name]=digest
            pace(cp,wp)
        reference=cache[inputs["clean","input"]]
        for condition in cases(cfg):
            input_kept={i for i,_ in match(reference,cache[inputs[condition,"input"]])}
            for name in ("input","gan"):
                key=inputs[condition,name]
                out=cache[key]
                pairs=match(reference,out)
                kept={i for i,_ in pairs}
                matched={j for _,j in pairs}
                records.append(dict(split=split,frame=fid,condition=condition,method=name,png_sha256=key,
                                    reference=len(reference),kept=len(kept),recovered=len(kept-input_kept),
                                    newly_lost=len(input_kept-kept),new=[v["cls"] for j,v in enumerate(out) if j not in matched]))
        print(split,fid,len(records),flush=True)
    assert len(records)==162
    write_json(args.out,dict(audit=audit,boxes_by_png_sha256=cache,records=records,
                             cpu_seconds=time.process_time()-cpu0,wall_seconds=time.monotonic()-wall0))


if __name__=="__main__":
    main()
