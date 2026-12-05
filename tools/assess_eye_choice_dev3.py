"""Compare effective donor choices on the three fixed atelili scenes."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from road_drops import contaminate
from run_sunny_pair import read_png
from stereo_fusion import restore_pair
from sunny_binocular import ROOT, DATA, select_donor


def main():
    runs = ROOT / "logs/runs"
    prior = json.loads((runs / "sunny-atelili-dev3-v1/results.json").read_text())
    manifest = {r["frame_id"]: r for r in csv.DictReader((ROOT / "manifests/sunny-v1.csv").open())}
    cfg = json.loads((ROOT / "configs/sunny_surface_v1.json").read_text())
    binary = ROOT / "artifacts/upstream/sps-2702e4d4/spsbin"
    records = []
    for scene in prior["records"]:
        fid = scene["frame"]
        row = manifest[fid]
        wet = []
        masks = []
        for side, key in (("L", "left"), ("R", "right")):
            clean = read_png(DATA/key/(fid+".png"), row[key+"_sha256"], rgb=True)
            image, mask, _ = contaminate(clean, fid, side=side)
            wet.append(image)
            masks.append(mask)
        _, alpha, warp, valid, _ = restore_pair(*wet, binary, return_geometry=True)
        _, eyes = select_donor(wet[0], warp, valid, valid, cfg)
        gt = read_png(DATA/"disparity"/(fid+".png"), row["disparity_sha256"]).astype(np.float32)/128
        yy, xx = np.indices(gt.shape, dtype=np.float32)
        eligible = (gt>0) & (xx>=gt) & (xx<1756) & (yy>=1.5)
        right = cv2.remap(masks[1].astype(np.uint8), xx-gt, yy-1.5, cv2.INTER_NEAREST)>0
        truth = masks[0].astype(int) + 2*right
        assert np.array_equal(np.bincount(truth[eligible], minlength=4), np.sum(scene["confusion"], axis=1))
        for code, label in [(1,"left_wet"), (2,"right_wet")]:
            region = eligible & (truth == code)
            weights = alpha[region]
            counts = np.bincount(eyes[region], minlength=4)
            records.append(dict(frame=fid, group=label, pixels=int(region.sum()),
                                y_default_left=int(counts[0]), y_explicit_left=int(counts[1]),
                                y_right=int(counts[2]), unavailable_left=int(counts[3]),
                                f_left=int((weights<0.5).sum()), f_right=int((weights>0.5).sum()),
                                f_tie=int((weights==0.5).sum()), f_zero=int((weights==0).sum()),
                                f_right_weight_sum=float(weights.sum(dtype=np.float64))))
    totals = {}
    for label in ("left_wet", "right_wet"):
        totals[label] = {key:sum(row[key] for row in records if row["group"]==label)
                         for key in records[0] if key not in ("frame","group")}
    report = ROOT/"logs/runs/sunny-eye-choice-dev3-v1"
    report.mkdir(exist_ok=True)
    (report/"results.json").write_text(json.dumps(dict(records=records,totals=totals),indent=2))
    print(totals)


if __name__ == "__main__":
    main()
