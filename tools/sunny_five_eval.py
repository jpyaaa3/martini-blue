"""Extend the frozen five-method RGB run with task and luminance scores."""
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

import numpy as np
from sunny402 import CFG, DATA, ROOT, WEIGHTS, frames
from sunny_matrix_io import checked_png, read_json, write_json, sha
from score_restoration_pair import error_sums

OUT = ROOT / "logs/runs/sunny-five402-v1"
QUEUE = ROOT / "artifacts/runs/sunny-five402-v1"
PREVIOUS = ROOT / "logs/runs/sunny-main402-v1"
METHODS = ("input", "gan", "yam", "fusion", "idt", "clarity")


def prepare(row):
    from deraindrop import generate
    from sunny_matrix_io import write_png
    fid = row["frame_id"]
    raw = checked_png(DATA / "left" / (fid + ".png"), row["left_sha256"])
    for cond in CFG["conditions"]:
        key = fid+"."+cond
        dst = QUEUE / "input" / (key+".png")
        if dst.exists():
            continue
        cfg = read_json(ROOT/"deraindrop"/(cond+".json"))
        left,mask,_,_=generate.generate(raw,cfg,fid,"L",CFG["replicate"])
        prev=read_json(PREVIOUS/"cpu"/(key+".json"))
        assert list(error_sums(raw[:800,:1756],left,mask)) == prev["sums"]["input"]
        write_png(QUEUE/"mask"/dst.name,mask.astype(np.uint8))
        write_png(dst,left)


def score_extra(task):
    method, path = task
    fid,cond=path.stem.split(".")
    dest=OUT/method/(path.stem+".json")
    if dest.exists():
        return
    clean=np.asarray(Image.open(DATA/"left"/(fid+".png")).crop((0,0,1756,800)))
    mask=np.asarray(Image.open(QUEUE/"mask"/path.name))!=0
    rgb=np.asarray(Image.open(path))
    from score_yolo_lines import objects,match,lines,measure
    boxes=objects(clean,model,demo)
    detected=objects(rgb,model,demo)
    pairs=match(boxes,detected)
    kept=sorted(i for i,j in pairs)
    matched={j for i,j in pairs}
    gt=np.ascontiguousarray(clean[:,:,::-1])
    bgr=np.ascontiguousarray(rgb[:,:,::-1])
    psnr=float(metrics.calc_psnr(bgr,gt))
    scores=dict(kept=kept,new=[b["cls"] for j,b in enumerate(detected) if j not in matched],
                lines=measure(lines(clean),lines(rgb),mask)[0],psnr=psnr if np.isfinite(psnr) else None,
                ssim=float(metrics.calc_ssim(bgr,gt)),rgb=error_sums(clean,rgb,mask),sha256=sha(path))
    write_json(dest,dict(frame=fid,condition=cond,reference=[b["cls"] for b in boxes],scores={method:scores}))
    # Keep the pilot preview. Release later temporary outputs after atomic scoring.
    if path.stem != (OUT/"keys.txt").read_text().splitlines()[0]:
        path.unlink(missing_ok=True)


def save_array(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, value)
    tmp.replace(path)


def gpu():
    import torch
    from deraindrop.predict import load_model, restore_rgb
    assert sha(WEIGHTS) == CFG["sources"]["gan_weights"]
    torch.set_num_threads(1)
    net = load_model(WEIGHTS, device="cuda")
    while not (OUT / "cpu.done").exists():
        for req in sorted(QUEUE.glob("*.request.npy")):
            dst = req.with_name(req.name.replace(".request.", ".gan."))
            if not dst.exists():
                save_array(dst, restore_rgb(net, np.load(req)))
            req.unlink(missing_ok=True)
        time.sleep(.2)


def setup():
    global model, demo, metrics
    import cv2
    import skimage.measure
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    skimage.measure.compare_psnr = peak_signal_noise_ratio
    skimage.measure.compare_ssim = structural_similarity
    sys.path.insert(0, str(ROOT / "author"))
    sys.path.insert(0, str(ROOT / "yolox_zoo"))
    import demo, metrics
    cv2.setNumThreads(1)
    model = demo.YoloX(str(ROOT / "yolox_zoo/weights.onnx"), confThreshold=.5, nmsThreshold=.5)


def scene(row):
    from deraindrop import generate
    from sunny_final_eval import BIN, head
    from score_yolo_lines import objects, match, lines, measure
    from stereo_fusion import align_sps
    fid = row["frame_id"]
    raw, other = [checked_png(DATA / eye / (fid + ".png"), row[eye + "_sha256"])
                  for eye in ("left", "right")]
    clean = raw[:CFG["height"], :CFG["width"]]
    gt = np.ascontiguousarray(clean[:,:,::-1])
    boxes = objects(clean, model, demo)
    reference = lines(clean)
    for cond in CFG["conditions"]:
        key = fid + "." + cond
        dest = OUT / "cells" / (key + ".json")
        if dest.exists():
            continue
        cfg = read_json(ROOT / "deraindrop" / (cond + ".json"))
        left, mask, _, _ = generate.generate(raw, cfg, fid, "L", CFG["replicate"])
        right, _, _, _ = generate.generate(other, cfg, fid, "R", CFG["replicate"])
        old = read_json(PREVIOUS / "cpu" / dest.name)
        assert int(mask.sum()) == old["wet"]
        expected = old["sums"]
        expected["gan"] = read_json(PREVIOUS / "gpu" / dest.name)
        request = QUEUE / (key + ".request.npy")
        restored = QUEUE / (key + ".gan.npy")
        if not restored.exists():
            save_array(request, left)
        aligned, valid, _ = align_sps(left, right, BIN)
        scores = {}
        for method in ("input", "yam", "fusion", "gan"):
            if method == "gan":
                deadline = time.monotonic() + 240
                while not restored.exists():
                    if time.monotonic() > deadline:
                        raise RuntimeError("GPU output timeout: " + key)
                    time.sleep(.25)
                image = np.load(restored)
            elif method == "input":
                image = left
            else:
                image = head(method, left, aligned, valid)
            assert list(error_sums(clean, image, mask)) == expected[method], (key, method)
            detected = objects(image, model, demo)
            pairs = match(boxes, detected)
            kept = sorted(i for i,j in pairs)
            matched = {j for i,j in pairs}
            bgr = np.ascontiguousarray(image[:,:,::-1])
            psnr = float(metrics.calc_psnr(bgr, gt))
            scores[method] = dict(kept=kept, new=[b["cls"] for j,b in enumerate(detected) if j not in matched],
                                  lines=measure(reference, lines(image), mask)[0],
                                  psnr=psnr if np.isfinite(psnr) else None, ssim=float(metrics.calc_ssim(bgr,gt)))
        write_json(dest, dict(frame=fid, condition=cond, reference=[b["cls"] for b in boxes], scores=scores))
        restored.unlink(missing_ok=True)
    return fid


if __name__ == "__main__":
    QUEUE.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] in ("prep","pilot"):
        rows=frames()
        OUT.mkdir(exist_ok=True,parents=True)
        (OUT/"keys.txt").write_text("".join(r["frame_id"]+"."+c+"\n" for r in rows for c in CFG["conditions"]))
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(prepare,rows[:1] if sys.argv[1]=="pilot" else rows))
    elif sys.argv[1]=="extra":
        with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
            while True:
                tasks=[(m,p) for m in ("idt","clarity") for p in (QUEUE/m).glob("*.png")
                       if not (OUT/m/(p.stem+".json")).exists()]
                if tasks:
                    list(pool.map(score_extra,tasks))
                elif all(len(list((OUT/m).glob("*.json")))==3216 for m in ("idt","clarity")):
                    break
                else:
                    time.sleep(3)
    elif sys.argv[1] == "gpu":
        gpu()
    else:
        from sunny_final_eval import BIN
        assert sha(BIN) == CFG["sources"]["sps"]
        assert sha(ROOT / "yolox_zoo/weights.onnx") == CFG["sources"]["yolo_weights"]
        assert sha(ROOT / "author/metrics.py") == "d8037a95ab18a7f6cd590497944c93d7a26755b2c866b7b3e3fed8f79cd1295b"
        with ProcessPoolExecutor(max_workers=int(sys.argv[2]), initializer=setup) as pool:
            for fid in pool.map(scene, frames()):
                print(fid, flush=True)
        (OUT / "cpu.done").touch()

