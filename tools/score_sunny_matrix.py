"""Score fixed RGB outputs and use ground truth only in post-restoration diagnostics."""
import argparse
import os
import sys
from pathlib import Path

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__ == "__main__":
    limit_cpu()
    wait_for_headroom(3.0)

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "NVIDIA:GPU:")
os.environ.setdefault("OPENCV_DNN_OPENCL_ALLOW_ALL_DEVICES","1")
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from run_sunny_pair import read_png
from score_restoration_pair import score_pair
from score_yolo_lines import lines, match, measure, objects
from qualify_sunny_yolo import check_boxes, network, qualify, setup
from sunny_matrix_io import (DATA, ROOT, cases, cell_dir, checked_png, log_dir, read_json,
                             right_cases, selected, sha, write_json)


def select_detector(cfg, zoo, demo, previous):
    """Reuse a qualified same-device cache, otherwise validate the executable graph here."""
    run=ROOT/"logs/runs/sunny-water-matrix-yolo-probe-v1"
    if (run/"results.json").is_file() and read_json(run/"record.json")["status"]=="success":
        prior=read_json(run/"results.json")
        audit=prior["audit"]
        compatible=(audit["qualified"] and audit["opencv"]==cv2.__version__ and
                    audit["device"]==cv2.ocl.Device_getDefault().name() and audit["qualifiers"]==48 and
                    audit["qualifier_sha256"]==sha(Path(__file__).with_name("qualify_sunny_yolo.py")) and
                    all(sha(zoo/name)==expected for name,expected in audit["library_sha256"].items()))
        if compatible:
            cv2.ocl.setUseOpenCL(True)
            candidate=network(zoo,demo,cv2.dnn.DNN_TARGET_OPENCL)
            fid=cfg["frames"]["dev"][0]
            src=cell_dir(cfg,"mono","dev",fid,"clean")
            key=read_json(src/"mono.json")["files"]["input.png"]
            rgb=checked_png(src/"input.png",key)
            try:
                check_boxes(prior["boxes_by_png_sha256"][key],objects(rgb,candidate,demo),audit)
                if "OCV/OCL" in candidate.net.dump():
                    return candidate,audit,prior["boxes_by_png_sha256"]
            except (ValueError,cv2.error):
                pass
    candidate,audit,cached=qualify(cfg,zoo,demo,previous)
    if candidate is not None:
        return candidate,audit,cached
    wait_for_headroom(3.0,180)
    audit["backend"]="OpenCV DNN CPU, 1 thread"
    return network(zoo,demo,cv2.dnn.DNN_TARGET_CPU),audit,{}


def diagnostics(clean, inp, left_mask, right_mask, aligned, raw_disp, gt, down):
    disparity = raw_disp.astype(np.float32) / 256
    y, x = np.indices(raw_disp.shape, dtype=np.float32)
    valid = (raw_disp > 0) & (x >= disparity)
    shifted = cv2.warpAffine(right_mask.astype(np.float32), np.float32([[1,0,0],[0,1,down]]),
                             raw_disp.shape[::-1], borderMode=cv2.BORDER_REFLECT_101)
    donor_wet = cv2.remap(shifted, x-disparity, y, cv2.INTER_LINEAR) > 0
    eligible = left_mask & valid & ~donor_wet
    inp_error = np.abs(np.subtract(inp, clean, dtype=np.int16)).sum(axis=2, dtype=np.int32)
    donor_error = np.abs(np.subtract(aligned, clean, dtype=np.int16)).sum(axis=2, dtype=np.int32)
    savings = inp_error - donor_error
    same_support = (gt > 0) & valid
    delta = np.abs(gt[same_support] - disparity[same_support])
    return dict(left_wet=int(left_mask.sum()), geometry_valid=int(valid.sum()),
                missing_at_left_wet=int((left_mask & ~valid).sum()),
                both_wet_at_estimated_match=int((left_mask & valid & donor_wet).sum()),
                eligible=int(eligible.sum()), donor_closer=int((eligible & (savings>0)).sum()),
                donor_equal=int((eligible & (savings==0)).sum()),
                true_mask_donor_saved_sum=int(savings[eligible].sum(dtype=np.int64)),
                best_of_two_in_wet_saved_sum=int(np.maximum(savings[left_mask & valid],0).sum(dtype=np.int64)),
                channels=3*left_mask.size, gt_samples=int((gt>0).sum()),
                gt_matched=int(same_support.sum()), epe_sum=float(delta.sum(dtype=np.float64)),
                gt_bad_over_3px=int((delta>3).sum()))


def score_one(clean, inp, out, mask, reference_y, reference_boxes, reference_lines, boxes, input_kept):
    stats = score_pair(clean, inp, out, mask)
    count = mask.size
    if mask.any() and (~mask).any():
        p = stats["wet_pixels"] / count
        assert abs(p*stats["inside_gain"]-(1-p)*stats["outside_damage"]-stats["net_gain"]) < 1e-10
    output_y = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    exact_y = np.array_equal(reference_y, output_y)
    pairs = match(reference_boxes, boxes)
    kept = {i for i, _ in pairs}
    paired_output = {j for _, j in pairs}
    line = measure(reference_lines, lines(out), mask)[0]
    return dict(**stats, psnr_db=None if exact_y else float(peak_signal_noise_ratio(reference_y, output_y, data_range=255)),
                psnr_inf=exact_y, ssim=float(structural_similarity(reference_y, output_y, data_range=255)),
                yolo_reference=len(reference_boxes), yolo_kept=len(kept),
                kept_ids=sorted(kept), yolo_new=[b["cls"] for j,b in enumerate(boxes) if j not in paired_output],
                recovered_classes=[reference_boxes[i]["cls"] for i in sorted(kept-input_kept)],
                newly_lost_classes=[reference_boxes[i]["cls"] for i in sorted(input_kept-kept)], lines=line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--zoo", type=Path, required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    zoo = args.zoo.resolve()
    demo=setup(zoo,cfg)
    sources = {p:sha(ROOT/p) for p in [cfg["protocol"], "tools/score_restoration_pair.py",
                                        "tools/score_yolo_lines.py", "tools/score_sunny_matrix.py",
                                        "tools/qualify_sunny_yolo.py"]}
    old = read_json(ROOT/"logs/runs/sunny-yolo-lines-dev3-v1/results.json")["records"]
    baseline = {(r["frame"],r["condition"]):r for r in old}
    detector, detector_audit, box_cache = select_detector(cfg,zoo,demo,baseline)
    def get_boxes(image,digest):
        if digest not in box_cache:
            box_cache[digest]=objects(image,detector,demo)
        return box_cache[digest]
    write_json(log_dir(cfg,"score")/"detector.json",detector_audit)
    config_sha = sha(args.config)
    results = []
    for split, fid, row in selected(cfg):
        clean = read_png(DATA/"left"/(fid+".png"), row["left_sha256"], rgb=True)[:, :cfg["width"]]
        gt = read_png(DATA/"disparity"/(fid+".png"), row["disparity_sha256"])[:, :cfg["width"]].astype(np.float32)/128
        ref_y = cv2.cvtColor(clean, cv2.COLOR_RGB2YCrCb)[:, :, 0]
        ref_lines = lines(clean)
        clean_files=read_json(cell_dir(cfg,"mono",split,fid,"clean")/"mono.json")["files"]
        ref_boxes = get_boxes(clean,clean_files["input.png"])
        if split == "dev":
            original_boxes = baseline[fid,cfg["conditions"][0]]["clean_boxes"]
            mapping = sorted(match(original_boxes,ref_boxes))
            assert len(mapping)==len(original_boxes)==len(ref_boxes)
            ref_boxes = [ref_boxes[j] for i,j in mapping]
        for condition in cases(cfg):
            wait_for_headroom(3.0, 180 if "CPU" in detector_audit["backend"] else 0)
            src = cell_dir(cfg,"mono",split,fid,condition)
            mono = read_json(src/"mono.json")
            left_sha = mono["files"]["input.png"]
            checkpoint = cell_dir(cfg,"score",split,fid,condition)/"scores.json"
            if checkpoint.exists():
                cached = read_json(checkpoint)
                if cached["sources"] != sources or cached["left_sha256"] != left_sha or cached["config_sha256"] != config_sha:
                    raise ValueError("Stale scoring checkpoint")
                results.append(cached)
                continue
            inp = checked_png(src/"input.png", left_sha)
            mask = checked_png(src/"mask.png", mono["files"]["mask.png"]) != 0
            right_mask = checked_png(src/"right-mask.png", mono["files"]["right-mask.png"]) != 0
            input_boxes = get_boxes(inp,left_sha)
            input_kept = {i for i,_ in match(ref_boxes, input_boxes)}
            prior = baseline.get((fid,condition))
            if prior and input_kept != {i for i,_ in prior["matched"]}:
                raise ValueError("Unchanged-input detector differs from frozen dev3 baseline")
            scores, oracle = {}, {}
            def add(key, directory, fname, expected):
                output = inp if key == "input" else checked_png(directory/fname, expected)
                boxes = get_boxes(output,expected)
                scores[key] = score_one(clean, inp, output, mask, ref_y, ref_boxes, ref_lines, boxes, input_kept)
                scores[key]["png_sha256"] = expected
            add("input",src,"input.png",left_sha)
            add("gan",src,"gan.png",mono["files"]["gan.png"])
            for right in right_cases(condition):
                dest = cell_dir(cfg,"stereo",split,fid,condition)/right
                rec = read_json(dest/"stereo.json")
                if rec["left_sha256"] != left_sha or rec["config_sha256"] != config_sha:
                    raise ValueError("Stereo used a different fixed input")
                for method in ("half","yam","fusion"):
                    name = method+".png"
                    add(right+"-"+method,dest,name,rec["files"][name])
                aligned = checked_png(dest/"aligned.png",rec["files"]["aligned.png"])
                disp = checked_png(dest/"disp.png",rec["files"]["disp.png"])
                rm = right_mask if right=="dirty" else np.zeros_like(right_mask)
                oracle[right] = diagnostics(clean, inp, mask, rm, aligned, disp, gt, cfg["right_down_px"])
                oracle[right]["status"] = rec["status"]
            if split=="dev" and condition.startswith("c07"):
                old_dir = ROOT/"logs/runs/sunny-c07-head-to-head-v1"/f"{cfg['frames']['dev'].index(fid)+1:02}"
                for previous in read_json(old_dir/"scores.json"):
                    key = previous["method"] if previous["right"]=="gan" else previous["right"]+"-"+previous["method"]
                    scores[key]["previous_c07_identical"] = scores[key]["png_sha256"] == previous["sha256"]
            result = dict(split=split,frame=fid,condition=condition,left_sha256=left_sha,config_sha256=config_sha,
                          sources=sources,methods=scores,diagnostics=oracle)
            write_json(checkpoint, result)
            results.append(result)
            print(len(results),split,fid[-12:],condition,flush=True)
    write_json(log_dir(cfg,"score")/"results.json",dict(cells=results,config_sha256=config_sha,
                                                        sources=sources, detector=detector_audit))


if __name__ == "__main__":
    main()
