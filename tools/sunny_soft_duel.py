"""Paired test of stored DeRaindrop and SPS context fusion on the two large soft conditions."""
import argparse
import os
from sunny_quiet import limit_cpu, wait_for_headroom

if __name__ == "__main__":
    limit_cpu()

from collections import Counter
from statistics import mean


def main(server=False):
    import cv2
    from score_restoration_pair import error_sums
    from stereo_fusion import align_sps, fuse
    from sunny_matrix_io import ROOT, cell_dir, checked_png, read_json, sha, write_json, write_png

    cfgpath = ROOT / "configs/sunny_water_matrix_v1.json"
    cfg = read_json(cfgpath)
    run = "sunny-soft-duel6-v1"
    out = ROOT / "logs/runs" / run
    artifacts = ROOT / "artifacts/runs" / run
    binary = ROOT / "artifacts/upstream/sps-2702e4d4/spsbin"
    assert sha(binary) == cfg["sources"]["sps"]
    cv2.setNumThreads(1)
    cached = read_json(ROOT / "logs/runs/sunny-water-matrix-rgb-v1/results.json")
    assert cached["config_sha256"] == sha(cfgpath)
    prior = {(r["frame"], r["condition"]):r for r in cached["cells"] if r["split"]=="test"}
    conditions = ["c04_05pct_large_few_soft", "c08_15pct_large_few_soft"]
    frames = cfg["frames"]["test"]
    assert len(set(frames)) == 6 and set(conditions) <= set(cfg["conditions"])
    rows = []
    for fid in frames:
        for cond in conditions:
            wait_for_headroom(5.0, 180)
            src = cell_dir(cfg, "mono", "test", fid, cond)
            meta = read_json(src / "mono.json")
            assert meta["config_sha256"] == sha(cfgpath)
            files = meta["files"]
            left = checked_png(src/"input.png", files["input.png"])
            right = checked_png(src/"right.png", files["right.png"])
            aligned, valid, _ = align_sps(left, right, binary, gentle=not server)
            fusion, _ = fuse(left, aligned, valid)
            digest = write_png(artifacts/fid/cond/"fusion.png", fusion)
            clean_dir = cell_dir(cfg, "mono", "test", fid, "clean")
            clean = checked_png(clean_dir/"input.png", read_json(clean_dir/"mono.json")["files"]["input.png"])
            gan = checked_png(src/"gan.png", files["gan.png"])
            wet = checked_png(src/"mask.png", files["mask.png"]) != 0
            scores = {}
            sums = {}
            for name, image in (("gan",gan),("fusion",fusion)):
                inside, outside = error_sums(clean,image,wet)
                sums[name] = dict(inside=inside,whole=inside+outside)
                scores[name] = dict(inside=inside/(3*int(wet.sum())),whole=(inside+outside)/clean.size)
            prev = prior[fid,cond]["output_abs_error_sum"]
            assert sums["gan"] == dict(inside=prev["inside"],whole=prev["inside"]+prev["outside"])
            winners = {}
            for area in ("inside","whole"):
                a,b = (sums[m][area] for m in ("gan","fusion"))
                winners[area] = "tie" if a==b else ("gan" if a<b else "fusion")
            rows.append(dict(frame=fid,condition=cond,input_files=files,fusion_sha256=digest,
                             sums=sums,mae=scores,winner=winners))
            write_json(out/"partial.json",rows)
            print(len(rows),fid,cond,winners,flush=True)
    summary = {}
    for cond in conditions:
        subset = [row for row in rows if row["condition"]==cond]
        summary[cond] = {}
        for area in ("inside","whole"):
            counts = Counter(row["winner"][area] for row in subset)
            summary[cond][area] = dict(wins={k:counts[k] for k in ("fusion","gan","tie")},
                mean_mae={m:mean(row["mae"][m][area] for row in subset) for m in ("fusion","gan")})
    write_json(out/"results.json",dict(records=rows,summary=summary,config_sha256=sha(cfgpath),
              opencv=cv2.__version__, server=server,
              code_sha256={p:sha(ROOT/"tools"/p) for p in ("sunny_soft_duel.py","stereo_fusion.py","score_restoration_pair.py")}))
    print(summary,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", action="store_true", help="Use one continuous low-priority CPU core on Linux")
    args = parser.parse_args()
    if args.server and os.name != "posix":
        parser.error("--server requires Linux")
    wait_for_headroom(5.0,180)
    main(args.server)
