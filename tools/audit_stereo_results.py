"""Verify frame/condition coverage and independently reconcile saved stereo scores."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
PIXELS = 1756 * 800
METHODS = ("input", "yamashita", "fusion", "oracle_left_mask")


def seed(frame, material, pct, side):
    key = f"v1|{frame}|{material}|{pct}|{side}|0"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def audit(run, kind, partial):
    folder = ROOT / "artifacts/runs" / run / "frames"
    manifest = list(csv.DictReader((ROOT / "manifests/sunny-v1.csv").open()))
    is_water = kind == "water-test"
    is_test = kind != "material-pilot"
    ids = {r["frame_id"] for r in manifest if
           (r["split"] == "test" if is_test else r["split"] == "dev" and r["pilot"] == "1")}
    assert len(ids) == (402 if is_test else 12)
    conditions = {"water-10-dirty"} if is_water else (
        {"clean-0-clear"} | {f"{m}-{p}-{s}" for m in ("water","mud","grime","insect")
                             for p in (5,15) for s in ("clear","dirty")})
    invalid_psnr = Counter()
    cond_counts = defaultdict(Counter)
    paired_inputs = {}
    seen = set()
    values = defaultdict(list)
    per_frame = []
    sums = Counter()
    files = folder.glob("2018*.json") if is_water else folder.glob("2018*/*.json")
    for path in sorted(files):
        row = json.loads(path.read_text())
        fid = row["frame"]
        cond = "water-10-dirty" if is_water else row["condition"]
        assert fid in ids and cond in conditions and (fid, cond) not in seen, path
        assert (path.stem == fid if is_water else path.parent.name == fid and path.stem == cond), path
        seen.add((fid, cond))
        mat, coverage, right = cond.split("-")
        pct = int(coverage)
        count = row["mask_count" if is_water else "mask_pixels"]
        assert abs(count / PIXELS - pct / 100) <= .01, path
        assert row["left_seed"] == (seed(fid,mat,pct,"L") if pct else None), path
        assert row["right_seed"] == (seed(fid,mat,pct,"R") if right == "dirty" else None), path
        assert count == sum(row[k] for k in ("left_gt_missing","left_gt_outside",
                                             "left_gt_right_clear","left_gt_right_dirty")), path
        if not is_water:
            assert count + row["outside_pixels"] == PIXELS, path
            assert abs(row["right_mask_pixels"]/PIXELS - (pct/100 if right=="dirty" else 0)) <= .01, path
        tp = row["true_positive" if is_water else "hits"]
        n = row["predicted" if is_water else "detected"]
        assert 0 <= tp <= min(count,n) and row["union"] == n + count - tp, path
        metrics_counts = cond_counts[cond]
        metrics_counts.update(frames=1, seconds=row["seconds"], left_pixels=count,
                             outside_pixels=PIXELS-count)
        metrics_counts.update({k:row[k] for k in ("left_gt_missing","left_gt_outside","left_gt_right_clear","left_gt_right_dirty")})
        for key,val in (("tp",tp),("detected",n),("actual",count),("union",row["union"]),
                        ("disparity_error",row["disp_abs_error" if is_water else "disparity_error"]),
                        ("disparity_samples",row["disp_samples" if is_water else "gt_samples"])):
            sums[key] += val
            metrics_counts[key] += val
        metrics = row if is_water else row["scores"]
        if not is_water and pct:
            pair = (fid, mat, pct)
            left_input = (row["left_seed"], count, metrics["input"])
            assert paired_inputs.setdefault(pair, left_input) == left_input, path
        assert metrics["input"]["outside"] == metrics["oracle_left_mask"]["outside"] == 0, path
        for method in METHODS:
            s = metrics[method]
            assert (s["inside"] is not None) == bool(count), path
            full = ((s["inside"] or 0)*count + s["outside"]*(PIXELS-count))/PIXELS
            assert math.isclose(full,s["full"],abs_tol=2e-6), path
            assert 0 <= s["full"] <= 1 and -1.00001 <= s["ssim"] <= 1.00001, path
            if s["psnr"] is None:
                assert s["full"] == 0, path
                invalid_psnr[(cond,method)] += 1
            for metric, value in s.items():
                if value is not None:
                    assert math.isfinite(value), path
                    values[(cond,method,metric)].append(value)
            per_frame.append(dict(frame=fid,condition=cond,method=method,**s,
                                  psnr_inf=s["psnr"] is None,seconds=row["seconds"],status="success",
                                  left_pixels=count,outside_pixels=PIXELS-count,
                                  right_seed=row["right_seed"],left_seed=row["left_seed"]))
    expected = len(ids) * len(conditions)
    print(f"{len(seen)}/{expected} unique frame-condition records verified.")
    if partial:
        return
    assert len(seen) == expected
    report = ROOT / "logs/runs" / run
    assert json.loads((report/"record.json").read_text())["status"] == "success"
    if is_water:
        summary = json.loads((folder/"summary.json").read_text())
        means = {("water-10-dirty",m):summary[m] for m in METHODS}
        for name,num,den in (("disparity_epe","disparity_error","disparity_samples"),
                             ("precision","tp","detected"),("recall","tp","actual"),("iou","tp","union")):
            assert math.isclose(summary[name],sums[num]/sums[den],rel_tol=1e-7)
    else:
        with (folder/"summary.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        means = {(r["condition"],r["method"]):r for r in rows}
        assert len(rows) == len(means) == len(conditions)*len(METHODS)
    for (cond,method,metric), numbers in values.items():
        assert math.isclose(float(means[(cond,method)][metric]), fmean(numbers), abs_tol=1e-7)
    with (report/"verified-scores.csv").open("w",newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=per_frame[0])
        writer.writeheader()
        writer.writerows(per_frame)
    with (report/"diagnostics.csv").open("w",newline="") as fp:
        entries = []
        for cond, counts in sorted(cond_counts.items()):
            def ratio(num,den):
                return counts[num]/counts[den] if counts[den] else None
            entries.append(dict(condition=cond,**counts,epe=ratio("disparity_error","disparity_samples"),
                                precision=ratio("tp","detected"),recall=ratio("tp","actual"),iou=ratio("tp","union"),
                                **{m+"_perfect_psnr":invalid_psnr[(cond,m)] for m in METHODS}))
        writer = csv.DictWriter(fp,fieldnames=entries[0])
        writer.writeheader()
        writer.writerows(entries)
    print("Saved verified frame scores, detection/disparity diagnostics and perfect-PSNR counts.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("kind", choices=("water-test","material-pilot","material-test"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    audit(args.run,args.kind,args.partial)
