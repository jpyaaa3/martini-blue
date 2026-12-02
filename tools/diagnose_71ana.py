"""Compare contour retrieval/morphology ablations with the frozen Sunny pilot."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np


class Trace:
    def __init__(self, retrieval, morphology):
        self.retrieval = retrieval
        self.morphology = morphology

    def __getattr__(self, key):
        return getattr(cv2, key)

    def dilate(self, image, *args, **kwargs):
        return cv2.dilate(image, *args, **kwargs) if self.morphology else image

    def morphologyEx(self, image, *args, **kwargs):
        return cv2.morphologyEx(image, *args, **kwargs) if self.morphology else image

    def findContours(self, image, mode, method):
        contours, tree = cv2.findContours(image, self.retrieval, method)
        self.contours = contours
        return contours, tree


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    args = p.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    assert digest == "eccf9d98896da793a0e0ef799b4bf8db1db50f2e63e8587f5259579b3feac8d2"
    spec = importlib.util.spec_from_file_location("detector", args.source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    totals = {}
    counters = []
    cases = {"baseline":(cv2.RETR_EXTERNAL,True), "nested":(cv2.RETR_LIST,True),
             "edges_only":(cv2.RETR_EXTERNAL,False),"nested_edges_only":(cv2.RETR_LIST,False)}
    rows = list(csv.DictReader((args.input/"frames.csv").open(encoding="utf8")))
    assert len(rows)==12
    for row in rows:
        path=args.input/row["frame_id"]
        for f,key in [("input","input"),("prediction","pred"),("truth","mask")]:
            assert hashlib.sha256((path/(f+".png")).read_bytes()).hexdigest()==row[key+"_sha256"]
        im=mod.resize_image(cv2.imread(str(path/"input.png")))
        predictions={}
        for case,(mode,morph) in cases.items():
            wrapper=Trace(mode,morph)
            mod.cv2=wrapper
            final,_=mod.detect_raindrops(im)
            predictions[case]=final
            if case=="baseline":
                unfiltered=np.zeros_like(final)
                after_upper=unfiltered.copy()
                after_area=unfiltered.copy()
                after_shape=unfiltered.copy()
                for contour in wrapper.contours:
                    area=cv2.contourArea(contour)
                    cv2.drawContours(unfiltered,[contour],-1,255,-1)
                    if area>4000: continue
                    cv2.drawContours(after_upper,[contour],-1,255,-1)
                    if area<15: continue
                    cv2.drawContours(after_area,[contour],-1,255,-1)
                    per=cv2.arcLength(contour,True)
                    _,_,w,h=cv2.boundingRect(contour)
                    if per and 4*np.pi*area/per**2>0.2 and 0.25<w/h<4:
                        cv2.drawContours(after_shape,[contour],-1,255,-1)
                predictions.update(all_contours=unfiltered,upper_area=after_upper,area=after_area,shape=after_shape)
        truth=cv2.imread(str(path/"truth.png"),0)>0
        for name,pred in predictions.items():
            mask=cv2.resize(pred,truth.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
            if name=="baseline":
                assert np.array_equal(mask,cv2.imread(str(path/"prediction.png"),0)>0)
            m=mask[:,:1756]
            t=truth[:,:1756]
            counts=np.array([(m&t).sum(),(m&~t).sum(),(~m&t).sum()],dtype=np.int64)
            totals[name]=totals.get(name,0)+counts
            counters.append([row["frame_id"],name,*map(int,counts)])
    summary={k:dict(tp=int(t),fp=int(f),fn=int(n),precision=t/(t+f),recall=t/(t+n),iou=t/(t+f+n)) for k,(t,f,n) in totals.items()}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (args.out/"frames.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["frame","case","tp","fp","fn"]); w.writerows(counters)
    print(json.dumps(summary))


if __name__=="__main__":
    main()
