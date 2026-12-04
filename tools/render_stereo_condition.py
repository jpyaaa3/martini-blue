"""Recreate an individual Sunny benchmark condition and export lossless artifacts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from road_materials import soil
from run_sunny_pair import projection_scale, read_png
from sps_pilot import sheet
from stereo_fusion import CONFIG_PATH, restore_pair
from sunny_binocular import DATA, ROOT
from validate_material_grid import score


def render(args):
    manifest = csv.DictReader((ROOT / "manifests/sunny-v1.csv").open())
    row = next((r for r in manifest if r["frame_id"] == args.frame), None)
    if row is None:
        raise ValueError(f"Unknown Sunny frame {args.frame}")
    if args.material == "clean":
        if args.coverage != 0 or args.right != "clear":
            raise ValueError("The clean control uses --coverage 0 --right clear")
    elif args.coverage not in ((5,10,15) if args.material == "water" else (5,15)):
        raise ValueError("Use a benchmark coverage for the chosen material")
    args.out.mkdir(parents=True, exist_ok=True)
    evaluation = args.out / "reference"
    evaluation.mkdir(exist_ok=True)
    inputs, clean, truth = {}, {}, {}
    details = {}
    for side, camera in (("L","left"), ("R","right")):
        original = read_png(DATA / camera / (args.frame + ".png"), row[camera+"_sha256"], rgb=True)
        clean[camera] = original
        diagnostics = {}
        if args.material == "clean" or (side == "R" and args.right == "clear"):
            inputs[camera] = original
            mask = np.zeros(original.shape[:2],bool)
            diagnostics = {k:np.zeros(mask.shape,np.float32) for k in ("strength","displacement_px")}
            info = {"seed":None}
        else:
            inputs[camera], mask, info = soil(original,args.frame,args.material,args.coverage,side,
                                              diagnostics=diagnostics)
        truth[camera] = mask
        np.savez_compressed(evaluation/(camera+".npz"), mask=mask, **diagnostics)
        Image.fromarray(original).save(evaluation/(camera+".png"))
        Image.fromarray(inputs[camera]).save(args.out/(camera+".png"))
        details[camera] = dict(seed=info["seed"],clean_sha256=row[camera+"_sha256"])
    restored,alpha,aligned = restore_pair(inputs["left"],inputs["right"],args.binary)
    Image.fromarray(restored).save(args.out/"restored.png")
    Image.fromarray(aligned).save(args.out/"aligned-right.png")
    Image.fromarray(np.rint(65535*alpha).astype(np.uint16)).save(args.out/"alpha.png")
    roi = np.s_[:,:1756]
    scale = projection_scale(DATA / "calibration" / (args.frame.split("_")[0]+".txt"))
    sheet(args.out/"report.jpg",
          [clean["left"],clean["right"],inputs["left"],inputs["right"],aligned,restored],
          ["Clean left","Clean right",f"Left | {args.material} {args.coverage}%",f"Right | {args.right}",
           "Aligned right | 20 m overlap","Restored left | 20 m overlap"],
          roi, math.ceil(scale/20), outline_from=4)
    receipt = dict(frame=args.frame,material=args.material,coverage_pct=args.coverage,right=args.right,
                   inputs=details,config_sha256=hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                   binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                   scores=score(restored[roi],clean["left"][roi],truth["left"][roi]))
    (args.out/"condition.json").write_text(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frame",required=True)
    p.add_argument("--material",choices=("clean","water","mud","grime","insect"),required=True)
    p.add_argument("--coverage",type=int,required=True)
    p.add_argument("--right",choices=("clear","dirty"),required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    render(p.parse_args())
