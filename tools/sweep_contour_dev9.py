"""Sweep only the contour score threshold, with a frozen donor and pixel weight."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from contour_blend_dev9 import ROOT, GLASS, prepare_blend, measure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream",type=Path)
    args=parser.parse_args()
    raw=args.upstream.read_text()
    assert hashlib.sha256(raw.encode()).hexdigest()=="9938c7c7ab9db4ffca6d7e6ed1ca1c209a2800ba8d5a093f6d2f72d6ffdde31a"
    src=compile(raw[raw.index("def K_Means"):raw.index("# Converting x,y")],str(args.upstream),"exec")
    cv2.setNumThreads(1)
    runs=ROOT/"logs/runs"
    prior=json.loads((runs/"sunny-contour-blend-dev9-v1/results.json").read_text())
    threshold=np.arange(101,dtype=np.float32)/100
    net=np.zeros(101,dtype=np.int64)
    frames={}
    for fid,previous in prior["frames"].items():
        clean,wet,masks,warp,valid,xx,score,blended=prepare_blend(fid,src)
        roi=xx<1756
        before=np.abs(wet[0].astype(np.int16)-clean[0]).sum(2,dtype=np.int32)
        full_after=np.abs(blended.astype(np.int16)-clean[0]).sum(2,dtype=np.int32)
        valid_roi=valid&roi
        level=np.searchsorted(threshold,score[valid_roi],side="right")-1
        diff=before[valid_roi]-full_after[valid_roi]
        curve=np.bincount(level,weights=diff,minlength=101)[::-1].cumsum()[::-1].astype(np.int64)
        net+=curve
        glass=np.zeros(valid.shape,np.uint8)
        for poly in GLASS.get(fid[-12:],[]):
            cv2.fillPoly(glass,[np.array(poly,np.int32)],1)
        groups=dict(whole=roi,drop=roi&masks[0],normal=roi&~masks[0],glass=roi&glass.astype(bool)&~masks[0])
        frames[fid]={}
        for pct in (25,50,75):
            chosen=valid&(score>=threshold[pct])
            after=np.where(chosen,full_after,before)
            row={g:measure(mask,before,after,chosen) for g,mask in groups.items()}
            assert row["whole"]["gain"]-row["whole"]["harm"]==curve[pct]
            if pct==25:
                assert all(row[g]==previous[g] for g in groups)
            frames[fid][pct]=row
        print(fid,flush=True)
    assert len(frames)==9
    total={}
    for pct in (25,50,75):
        total[pct]={}
        for g in groups:
            vals=[v[pct][g] for v in frames.values()]
            total[pct][g]={k:sum(x[k] for x in vals) for k in vals[0]}
    out=runs/"sunny-contour-threshold-dev9-v1"
    out.mkdir(exist_ok=True)
    (out/"results.json").write_text(json.dumps(dict(frames=frames,total=total),indent=2))
    with (out/"threshold-scan.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["threshold_percent","input_minus_output_RGB_absolute_error_sum"])
        writer.writerows(enumerate(net.tolist()))
    for pct,row in total.items():
        print(pct,[(g,x["candidate"],x["input"]-x["output"],round(x["output"]/3/x["n"],5)) for g,x in row.items()],
              "scenes improved",sum(v[pct]["whole"]["gain"]>v[pct]["whole"]["harm"] for v in frames.values()))
    print("positive thresholds",np.flatnonzero(net>0).tolist())


if __name__=="__main__":
    main()
