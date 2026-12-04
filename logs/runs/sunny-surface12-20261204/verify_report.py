"""Verify and publish the fixed Sunny 12-pair disparity plane pilot."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

run=Path("artifacts/runs/sunny-surface12-20261204")
prior=run.with_name("sunny-binocular12-20261204")
dest=Path("logs/runs")/run.name
report=dest/"report"
report.mkdir(exist_ok=True)
def rows(path):
    with (path/"frames.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))
frames=rows(run)
old=rows(prior)
assert len(frames)==len(old)==12
def total(key):
    return sum(float(row[key]) for row in frames)
for current, previous in zip(frames,old):
    assert current["frame_id"]==previous["frame_id"]
    folder=run/f"{int(current['index']):02d}"
    def image(name):
        return np.asarray(Image.open(folder/(name+".png")))
    output=np.where((image("eye_codes")==2)[...,None],image("aligned_right"),image("left"))
    assert np.array_equal(output,image("restored"))
    with Image.open(folder/"comparison.jpg") as sheet:
        assert sheet.size==(1756,1308)
    shutil.copyfile(folder/"comparison.jpg",report/(folder.name+".jpg"))
stats={k:total(k) for k in ("center_px","old_holes","new_holes","water_old_holes","water_added","new_water_used","new_water_gt","new_water_within2")}
for k in ("new_water_old_error","new_water_out_error","new_water_donor_error"):
    stats[k+"_mae"]=total(k)/stats["water_added"]
stats["new_water_epe"]=total("new_water_epe_sum")/stats["new_water_gt"]
stats["frames_better_inside_than_prior"]=sum(float(a["restored_inside"])<float(b["restored_inside"]) for a,b in zip(frames,old))
for name, records in [("old",old),("new",frames)]:
    for key in ("restored_inside","restored_outside","restored_psnr","restored_ssim","input_inside"):
        stats[name+"_"+key]=float(np.mean([float(r[key]) for r in records]))
for name in ("frames.csv","summary.json"):
    shutil.copyfile(run/name,dest/name)
(dest/"comparison.json").write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
