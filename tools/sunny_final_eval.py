"""Fixed six-scene Sunny comparison. Run in the remote project root."""
import argparse
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from sunny_matrix_io import ROOT, cell_dir, checked_png, read_json, sha, write_json, write_png

CFG = read_json(ROOT / "configs/sunny_water_matrix_v1.json")
SURFACE = read_json(ROOT / "configs/sunny_surface_v1.json")
OUT = ROOT / "logs/runs/sunny-final-six-v1"
ART = ROOT / "artifacts/runs/sunny-final-six-v1"
BIN = ROOT / "artifacts/upstream/sps-2702e4d4/spsbin"
FRAMES = CFG["frames"]["test"]
CONDS = CFG["conditions"]
METHODS = ("input", "gan", "half", "yam", "fusion")
SOFT = [c for c in CONDS if c.startswith(("c04","c08"))]


def image_at(frame, condition, name):
    folder = cell_dir(CFG, "mono", "test", frame, condition)
    meta = read_json(folder / "mono.json")
    assert meta["config_sha256"] == sha(ROOT/"configs/sunny_water_matrix_v1.json")
    filename = name + ".png"
    return checked_png(folder/filename, meta["files"][filename])


def head(method, left, aligned, valid):
    import cv2
    from sunny_binocular import select_donor
    from stereo_fusion import fuse
    if method == "half":
        return np.where(valid[...,None],cv2.addWeighted(left,.5,aligned,.5,0),left)
    if method == "yam":
        return select_donor(left,aligned,valid,valid,SURFACE)[0]
    return fuse(left,aligned,valid)[0]


def old_fusion(fid, cond):
    old = read_json(ROOT/"logs/runs/sunny-soft-duel6-v1/results.json")
    row = next(r for r in old["records"] if (r["frame"],r["condition"])==(fid,cond))
    return checked_png(ROOT/"artifacts/runs/sunny-soft-duel6-v1"/fid/cond/"fusion.png",row["fusion_sha256"])


def matrix():
    from score_restoration_pair import score_pair
    from stereo_fusion import align_sps
    prior = read_json(ROOT/"logs/runs/sunny-water-matrix-rgb-v1/results.json")
    known = {(r["frame"],r["condition"]):r for r in prior["cells"] if r["split"]=="test"}
    rows = []
    for fid in FRAMES:
        clean = image_at(fid,"clean","input")
        for cond in CONDS:
            left,right = (image_at(fid,cond,k) for k in ("input","right"))
            aligned,valid,_ = align_sps(left,right,BIN)
            images = {"input":left,"gan":image_at(fid,cond,"gan")}
            for m in METHODS[2:]:
                images[m] = head(m,left,aligned,valid)
            if cond in SOFT:
                assert np.array_equal(images["fusion"],old_fusion(fid,cond))
            wet = image_at(fid,cond,"mask") != 0
            scores = {m:score_pair(clean,left,img,wet) for m,img in images.items()}
            assert scores["gan"]["output_abs_error_sum"]==known[fid,cond]["output_abs_error_sum"]
            files = {m:write_png(ART/fid/cond/(m+".png"),images[m]) for m in METHODS[2:]}
            rows.append(dict(frame=fid,condition=cond,scores=scores,files=files,valid=int(valid.sum())))
            write_json(OUT/"matrix-partial.json",rows)
            print(len(rows),fid,cond,flush=True)
    write_json(OUT/"matrix.json",rows)


def downstream():
    import cv2
    from score_yolo_lines import objects, match, lines, measure
    from sunny_visible_contours import segments, choose, supported, trace_points, longest_missing
    sys.path.insert(0,str(ROOT/"yolox_zoo"))
    import demo
    weights = ROOT/"yolox_zoo/weights.onnx"
    assert sha(weights)==CFG["sources"]["yolo_weights"]
    model = demo.YoloX(str(weights),confThreshold=.5,nmsThreshold=.5)
    tracecfg = read_json(ROOT/"configs/sunny_visible_contours_v1.json")
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    rows, anchors, excluded = [], [], []
    for fid in FRAMES:
        clean = image_at(fid,"clean","input")
        reference = objects(clean,model,demo)
        clean_lines = lines(clean)
        raw = segments(lsd,clean,tracecfg["minimum_segment_px"])
        current = []
        for anchor in (a for a in tracecfg["anchors"] if a["frame"]==fid):
            try:
                ref = choose(anchor,raw,tracecfg)
            except ValueError:
                excluded.append(anchor)
                continue
            assert supported(trace_points(ref),raw,tracecfg).all()
            current.append(ref)
        anchors.extend(current)
        for cond in SOFT:
            mask = image_at(fid,cond,"mask") != 0
            baseline = set()
            for m in ("input","gan","fusion"):
                rgb = old_fusion(fid,cond) if m=="fusion" else image_at(fid,cond,m)
                boxes = objects(rgb,model,demo)
                pairs = match(reference,boxes)
                retained = {i for i,j in pairs}
                matched = {j for i,j in pairs}
                if m=="input":
                    baseline = retained
                line = measure(clean_lines,lines(rgb),mask)[0]
                traces = []
                detected = segments(lsd,rgb,tracecfg["minimum_segment_px"])
                for ref in current:
                    kept = supported(trace_points(ref),detected,tracecfg)
                    traces.append(dict(label=ref["label"],category=ref["category"],kept=int(kept.sum()),
                                       points=len(kept),gap=longest_missing(kept)))
                rows.append(dict(frame=fid,condition=cond,method=m,reference=reference,boxes=boxes,
                    kept=sorted(retained),recovered=sorted(retained-baseline),lost=sorted(baseline-retained),
                    new=[b["cls"] for j,b in enumerate(boxes) if j not in matched],lines=line,traces=traces))
        print(fid,len(rows),flush=True)
    write_json(OUT/"downstream.json",dict(records=rows,anchors=anchors,excluded=excluded))


def cost(m):
    import gc
    import threading
    def tree_rss():
        page = os.sysconf("SC_PAGE_SIZE")
        stack = [os.getpid()]
        total = 0
        while stack:
            pid = stack.pop()
            try:
                total += int(Path(f"/proc/{pid}/statm").read_text().split()[1])*page
                stack.extend(map(int,Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))
            except (FileNotFoundError,ProcessLookupError):
                continue
        return total/2**20
    torch = None
    if m=="gan":
        import torch
        from deraindrop.predict import load_model,restore_rgb
        torch.set_num_threads(1)
        model = load_model(ROOT/"author/weights/gen.pkl",device="cuda")
    else:
        from stereo_fusion import align_sps
    cond = CONDS[6]
    rows = []
    for n,fid in enumerate([FRAMES[1],FRAMES[0],FRAMES[3],FRAMES[5]]):
        left = image_at(fid,cond,"input")
        right = image_at(fid,cond,"right") if m in METHODS[2:] else None
        gc.collect()
        if torch:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        res = {}
        peak_tree = [tree_rss()]
        stop = threading.Event()
        def sample():
            while not stop.wait(.025):
                peak_tree[0] = max(peak_tree[0],tree_rss())
        thread = threading.Thread(target=sample,daemon=True)
        thread.start()
        start = time.perf_counter_ns()
        if m=="gan":
            output = restore_rgb(model,left)
            torch.cuda.synchronize()
        elif m=="input":
            output = left
        else:
            aligned,valid,_ = align_sps(left,right,BIN,resources=res)
            output = head(m,left,aligned,valid)
        elapsed = (time.perf_counter_ns()-start)/1e6
        stop.set()
        thread.join()
        peak_tree[0] = max(peak_tree[0],tree_rss())
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        if n:
            expected = (image_at(fid,cond,m) if m in METHODS[:2] else
                checked_png(ART/fid/cond/(m+".png"),next(r for r in read_json(OUT/"matrix.json")
                if r["frame"]==fid and r["condition"]==cond)["files"][m]))
            diff = np.abs(output.astype(np.int16)-expected)
            rows.append(dict(frame=fid,ms=elapsed,parent_peak_mib=peak,
                sampled_tree_peak_mib=peak_tree[0],
                sps_peak_mib=res.get("linux_peak_rss_kib",0)/1024,
                cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20 if torch else 0,
                cuda_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if torch else 0,
                max_difference=int(diff.max()),mean_difference=float(diff.mean())))
            if m=="fusion" and fid==FRAMES[3]:
                write_png(ART/"figure-aligned.png",aligned)
    write_json(OUT/("cost-"+m+".json"),dict(method=m,rows=rows,affinity=sorted(os.sched_getaffinity(0)),
        gpu=torch.cuda.get_device_name() if torch else None,torch=torch.__version__ if torch else None))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["matrix","downstream",*METHODS])
    stage=p.parse_args().stage
    assert len(FRAMES)==6 and len(CONDS)==8 and len(SOFT)==2 and sha(BIN)==CFG["sources"]["sps"]
    if stage!="gan":
        import cv2
        cv2.setNumThreads(1)
    if stage=="matrix":
        matrix()
    elif stage=="downstream":
        downstream()
    else:
        cost(stage)
