"""One-at-a-time ablations. Reuse the same SPS inference for all settings."""
import csv
import json

import cv2
import numpy as np

from edge_continuity_dev3 import DATA, ROOT, contaminate, detect, read_png, restore_pair

VARIANTS = {
    "baseline": {},
    "margin_2": {"margin": 2},
    "margin_positive": {"margin": 1e-6},
    "candidate_5": {"candidate_diff": 5},
    "anchor_diff_25": {"anchor_diff": 25},
    "anchor_strength_2": {"anchor_strength": 2},
    "disparity_6": {"disparity_tol": 6},
    "one_endpoint": {"one_endpoint": True},
    "valid_no_erosion": {"erosion": 1},
}


def main():
    prior = json.loads((ROOT/"logs/runs/sunny-edge-continuity-dev3-v1/results.json").read_text())
    scenes = json.loads((ROOT/"logs/runs/sunny-atelili-dev3-v1/results.json").read_text())["records"]
    manifest = {r["frame_id"]:r for r in csv.DictReader((ROOT/"manifests/sunny-v1.csv").open())}
    frames = {}
    totals = {k:np.zeros((4,3,3),int) for k in VARIANTS}
    for scene in scenes:
        fid = scene["frame"]
        row = manifest[fid]
        wet, masks = [], []
        for key,side in (("left","L"),("right","R")):
            clean = read_png(DATA/key/(fid+".png"),row[key+"_sha256"],rgb=True)
            image, mask, _ = contaminate(clean,fid,side=side)
            wet.append(image)
            masks.append(mask)
        _,_,warp,valid,disp = restore_pair(*wet, ROOT/"artifacts/upstream/sps-2702e4d4/spsbin",return_geometry=True)
        gt = read_png(DATA/"disparity"/(fid+".png"),row["disparity_sha256"]).astype(np.float32)/128
        yy,xx = np.indices(gt.shape,dtype=np.float32)
        eligible = (gt>0)&(xx>=gt)&(xx<1756)&(yy>=1.5)
        right = cv2.remap(masks[1].astype(np.uint8),xx-gt,yy-1.5,cv2.INTER_NEAREST)>0
        truth = (masks[0].astype(int)+2*right)[eligible]
        frames[fid] = {}
        for name,params in VARIANTS.items():
            if name.startswith("margin_"):
                threshold = params["margin"]
                pred = np.where(delta>=threshold,1,np.where(delta<=-threshold,2,0))
            else:
                scores, decisions = detect(wet[0],warp,valid,disp,**params)
                pred = decisions[eligible]
            if name=="baseline":
                baseline = pred.copy()
                delta = (scores[0]-scores[1])[eligible]
            counts = np.bincount(9*truth+3*baseline+pred,minlength=36).reshape(4,3,3)
            assert np.array_equal(counts.sum(2), prior["frames"][fid]["counts"])
            totals[name] += counts
            frames[fid][name] = counts.tolist()
        print(fid,flush=True)

    folder = ROOT/"logs/runs/sunny-edge-ablation-dev3-v1"
    folder.mkdir(exist_ok=True)
    summary = []
    for name,t in totals.items():
        mat=t.sum(1)
        correct=mat[1,1]+mat[2,2]
        wrong=mat[1,2]+mat[2,1]
        summary.append(dict(variant=name,left_correct=int(mat[1,1]),right_correct=int(mat[2,2]),
                            wrong=int(wrong), coverage=float((correct+wrong)/mat[1:3].sum()),
                            correct_added=int(t[1,0,1]+t[1,2,1]+t[2,0,2]+t[2,1,2]),
                            correct_lost=int(t[1,1,0]+t[1,1,2]+t[2,2,0]+t[2,2,1]),
                            clean_fp=int(mat[0,1:].sum()),clean_fp_added=int(t[0,0,1:].sum()),
                            clean_fp_lost=int(t[0,1:,0].sum())))
    with (folder/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (folder/"results.json").write_text(json.dumps(dict(variants=VARIANTS,axes=["truth: clean/L/R/both","baseline: abstain/L/R","variant: abstain/L/R"],frames=frames),indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
