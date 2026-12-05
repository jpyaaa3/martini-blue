"""Frozen original local stereo rule on disjoint development frames."""
import csv
import json
import cv2
import numpy as np
from material_eye_swap import ROOT, DATA, render, align, hypothesis, crop, read_png, X, Y


def main():
    runs = ROOT / "logs/runs"
    previous3 = json.loads((runs/"sunny-material-eye-swap-dev3-v1/results.json").read_text())
    previous9 = json.loads((runs/"sunny-refraction-flip-dev9-v1/results.json").read_text())
    excluded = {row["frame"] for row in previous3 + previous9["records"]}
    with (ROOT/"manifests/sunny-v1.csv").open() as f:
        pool = [r for r in csv.DictReader(f) if r["split"]=="dev" and r["pilot"]=="0" and r["frame_id"] not in excluded]
    selected = pool[3::7]
    assert len(pool)==63 and len(selected)==9
    records=[]
    for row in selected:
        fid=row["frame_id"]
        clean=[read_png(DATA/k/(fid+".png"),row[k+"_sha256"],rgb=True) for k in ("left","right")]
        gt=read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(float)/128
        h,w=gt.shape
        left=(round(w*.55),round(h*.64))
        sample=crop(gt,left,24)
        shift=float(np.median(sample[sample>0]))
        centers=[left,(round(left[0]-shift),left[1]-1)]
        for wet in (-1,0,1):
            inputs=clean.copy()
            if wet>=0:
                inputs[wet],_=render(clean[wet],centers[wet],"water")
            gains=[]
            supports=[]
            donors=[]
            for j,c in enumerate(centers):
                t,ref,dx=align(inputs[j],inputs[1-j],c,j)
                stats,_,support=hypothesis(t,ref)
                gains.append(stats["gain"])
                supports.append(support)
                donors.append(cv2.remap(inputs[1-j],X+c[0]-48+dx,Y+c[1]-48+(-1.5 if j==0 else 1.5),cv2.INTER_LINEAR))
            decision=int(np.argmax(gains)) if max(gains)>=1 and abs(gains[0]-gains[1])>=.5 else -1
            scores=dict(input=0.,half=0.,auto=0.)
            for j,c in enumerate(centers):
                base=crop(inputs[j],c,48)
                truth=crop(clean[j],c,48).astype(float)
                blend=cv2.addWeighted(base,.5,donors[j],.5,0)
                auto=np.where((supports[j] & (j==decision))[...,None],donors[j],base)
                for k,im in zip(scores,(base,blend,auto)):
                    scores[k]+=np.abs(truth-im).mean()/2
            records.append(dict(frame=fid,wet=wet,decision=decision,mae=scores))
    summary={}
    for label,subset in (("wet",[r for r in records if r["wet"]>=0]),("clean",[r for r in records if r["wet"]<0])):
        scene=np.array([[np.mean([r["mae"][k] for r in subset if r["frame"]==s["frame_id"]]) for k in ("input","half","auto")] for s in selected])
        comparisons={}
        for name,diff in (("auto_vs_input",scene[:,0]-scene[:,2]),("auto_vs_half",scene[:,1]-scene[:,2]),("half_vs_input",scene[:,0]-scene[:,1])):
            comparisons[name]=dict(mean=float(diff.mean()),wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
        summary[label]=dict(comparisons=comparisons,abstained=sum(r["decision"]<0 for r in subset),correct=sum(r["decision"]==r["wet"] and r["wet"]>=0 for r in subset))
    out=runs/"sunny-frozen-water-dev9b-v1"
    out.mkdir(exist_ok=True)
    (out/"results.json").write_text(json.dumps(dict(selection="remaining 63, [3::7]",records=records,summary=summary),indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    main()
