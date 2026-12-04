"""Paired counterfactual audit of donor availability on the fixed Sunny pilot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from road_drops import contaminate
from run_sunny_pair import read_png
from sunny_binocular import DATA, ROOT, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    previous = ROOT / "artifacts/runs/sunny-binocular12-20261204"
    frames = list(csv.DictReader((ROOT / "manifests/sunny-v1.csv").open()))
    frames = [r for r in frames if r["split"] == "dev" and r["pilot"] == "1"]
    assert len(frames) == 12
    totals = {}
    records = []
    for idx, row in enumerate(frames, 1):
        fid = row["frame_id"]
        left, right = [read_png(DATA / side / (fid+".png"), row[side+"_sha256"], rgb=True)
                       for side in ("left","right")]
        dirty, truth, _ = contaminate(left, fid, side="L")
        folder = previous / f"{idx:02d}"
        assert np.array_equal(np.array(Image.open(folder/"left.png")), dirty[:,:1756])
        # Center of the common reporting ROI. Keep full camera images for stereo.
        center = np.s_[:,cfg["disparities"]:1756-cfg["disparities"]]
        clean = restore(left,right,cfg)[1][center] != 3
        lone = restore(dirty,right,cfg)[1][center] != 3
        both = np.asarray(Image.open(folder/"eye_codes.png"))[center] != 3
        mask = truth[center]
        for condition, current in [("left_only",lone),("both_dirty",both)]:
            for label, region in [("left_drop",mask),("outside_left_drop",~mask)]:
                values = [int(np.sum(region & event)) for event in
                          (clean & current, clean & ~current, ~clean & current, ~clean & ~current)]
                key = condition+"_"+label
                totals[key] = np.array(values) + totals.get(key,0)
                records.append([fid,condition,label,*values])
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"frames.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame","condition","left_region","valid_both","lost","gained","invalid_both"])
        writer.writerows(records)
    stats = {}
    for key, (kept,lost,gained,missing) in totals.items():
        n = kept+lost+gained+missing
        stats[key] = dict(pixels=int(n),clean_valid_pct=100*(kept+lost)/n,
                          current_valid_pct=100*(kept+gained)/n,lost_of_clean_valid_pct=100*lost/(kept+lost),
                          lost=int(lost),invalid_both=int(missing))
    (args.out/"summary.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
