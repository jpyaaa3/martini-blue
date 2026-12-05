"""Compare the frozen adaptive and equal mixtures on identical candidate pixels."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from contour_blend_dev9 import ROOT, GLASS, prepare_blend


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("upstream",type=Path)
    raw=parser.parse_args().upstream.read_text()
    assert hashlib.sha256(raw.encode()).hexdigest()=="9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a"
    source=compile(raw[raw.index("def K_Means"):raw.index("# Converting x,y")],"upstream","exec")
    cv2.setNumThreads(1)
    runs=ROOT/"logs/runs"
    prior=json.loads((runs/"sunny-contour-threshold-dev9-v1/results.json").read_text())
    totals={}
    frames={}
    for fid,ref in prior["frames"].items():
        arrays,w,half=prepare_blend(fid,source,include_mix=True)
        clean,wet,masks,_,valid,xx,score,adaptive=arrays
        def error(img):
            return np.abs(img.astype(np.int16)-clean[0]).sum(2)
        a,b=error(half),error(adaptive)
        glass=np.zeros(valid.shape,np.uint8)
        for poly in GLASS.get(fid[-12:],[]):
            cv2.fillPoly(glass,[np.array(poly,np.int32)],1)
        groups=dict(normal=~masks[0],glass=glass.astype(bool)&~masks[0],drop=masks[0])
        frames[fid]={}
        for pct in (25,50,75):
            chosen=(xx<1756)&valid&(score>=pct/100)
            for k,group in groups.items():
                sel=chosen&group
                n=int(sel.sum())
                assert n==ref[str(pct)][k]["candidate"]
                old=a[sel]
                new=b[sel]
                if k!="drop":
                    assert int(new.sum())==ref[str(pct)][k]["output"]
                vals=dict(n=n,half=int(old.sum()),adaptive=int(new.sum()),better=int((old>new).sum()),worse=int((old<new).sum()),equal=int((old==new).sum()),half_weight=int((w[sel]==0.5).sum()))
                key=f"{pct}-{k}"
                frames[fid][key]=vals
                if key not in totals:
                    totals[key]=dict.fromkeys(vals,0)
                for name,value in vals.items():
                    totals[key][name]+=value
        print(fid,flush=True)
    out=runs/"sunny-contour-weight-audit-dev9-v1"
    out.mkdir(exist_ok=True)
    (out/"results.json").write_text(json.dumps(dict(frames=frames,total=totals),indent=2))
    for key,d in totals.items():
        if d["n"]:
            print(key,*[round(d[k]/(3*d["n"]),3) for k in ("half","adaptive")], "saved%",round(100*(1-d["adaptive"]/d["half"]),1),"half weight%",round(100*d["half_weight"]/d["n"],1))

if __name__=="__main__":
    main()
