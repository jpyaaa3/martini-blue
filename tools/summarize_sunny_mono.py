"""Read the already saved single-view PNGs under a 15%-of-one-core CPU budget."""
import argparse
import time
from pathlib import Path
from statistics import mean

from sunny_quiet import limit_cpu, wait_for_headroom
if __name__ == "__main__":
    limit_cpu()
    wait_for_headroom(1.25)

from profile_sunny_matrix import resident_reader
from score_restoration_pair import score_pair
from sunny_matrix_io import ROOT, cases, cell_dir, checked_png, log_dir, read_json, selected, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    cfg = read_json(args.config)
    mono_index = log_dir(cfg,"mono")/"index.json"
    all_cells = read_json(mono_index)["cells"]
    records = {(r["split"],r["frame"],r["condition"]):r for r in all_cells}
    old = read_json(ROOT/"logs/runs/sunny-eval-protocol-c07-v21/results.json")["records"]
    original = {row["frame"]:row for row in old if row["method"]=="gan"}
    read_rss = resident_reader()
    peak = read_rss()
    cpu_start, wall_start = time.process_time(), time.monotonic()
    rows = []
    for split,fid,_ in selected(cfg):
        d = cell_dir(cfg,"mono",split,fid,"clean")
        clean = checked_png(d/"input.png",records[split,fid,"clean"]["files"]["input.png"])
        for condition in cases(cfg):
            wait_for_headroom(1.25)
            cpu0,wall0 = time.process_time(),time.monotonic()
            folder = cell_dir(cfg,"mono",split,fid,condition)
            meta = records[split,fid,condition]
            def load(name):
                return checked_png(folder/name,meta["files"][name])
            inp, out, mask = load("input.png"),load("gan.png"),load("mask.png")!=0
            scores = score_pair(clean,inp,out,mask)
            if fid in original and condition.startswith("c07"):
                for key in ("inside_gain","outside_damage","net_gain"):
                    assert abs(scores[key]-original[fid][key]) < 1e-12
            rows.append(dict(split=split,frame=fid,condition=condition,source_sha256=meta["files"],
                             **scores))
            peak = max(peak,read_rss())
            del inp,out,mask
            # Allow UI work between short decode/score bursts on the single idle-priority core.
            time.sleep(max(0,(time.process_time()-cpu0)/.15-(time.monotonic()-wall0)))
        print(split,fid,len(rows),flush=True)
    assert len(rows)==len(records)==81
    summary = {}
    for split in cfg["frames"]:
        groups = {}
        for condition in [*cases(cfg),"all_wet"]:
            group = [r for r in rows if r["split"]==split and
                     (r["condition"]==condition or (condition=="all_wet" and r["condition"]!="clean"))]
            groups[condition] = {key:mean(r[key] for r in group)
                                 for key in ("input_full_mae","output_full_mae","outside_damage","net_gain")}
            groups[condition].update(cases=len(group),net_wins=sum(r["net_gain"]>0 for r in group),
                                     inside_gain=None if condition=="clean" else mean(r["inside_gain"] for r in group))
        summary[split] = groups
    wall = time.monotonic()-wall_start
    cpu = time.process_time()-cpu_start
    write_json(args.out,dict(cells=rows,by_split=summary,config_sha256=sha(args.config),
                             mono_index_sha256=sha(mono_index),verifier_sha256=sha(Path(__file__)),
                             pixel_scorer_sha256=sha(ROOT/"tools/score_restoration_pair.py"),
                             cpu_seconds=cpu,wall_seconds=wall,worker_sampled_rss_bytes=peak,
                             cpu_core_equivalents=cpu/wall))


if __name__ == "__main__":
    main()
