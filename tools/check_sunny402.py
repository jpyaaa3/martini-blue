"""Verify main-run coverage and counts independently of the remote driver."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

repo, results = map(Path, sys.argv[1:3])
data = json.loads(results.read_text())
cfg = json.loads((repo / "configs/sunny_water_matrix_v1.json").read_text())
with (repo / "manifests/sunny-v1.csv").open() as file:
    frames = {r["frame_id"] for r in csv.DictReader(file) if r["split"] == "test"}
conditions = cfg["conditions"]
cells = {(v["frame"], v["condition"]): v for v in data["cells"]}
assert len(data["cells"]) == len(cells) == 3216
assert set(cells) == {(f,c) for f in frames for c in conditions}
keys = ("input", "gan", "half", "yam", "fusion")
votes = defaultdict(Counter)
maes = defaultdict(list)
pixels = cfg["width"] * cfg["height"]
for (fid, cond), cell in cells.items():
    s = cell["sums"]
    assert set(s) == set(keys) and s["input"][1] == 0 and 0 < cell["wet"] < pixels
    for k in keys:
        maes[k].append(sum(s[k]) / (3 * pixels))
    for region, index in (("whole", None), ("wet", 0)):
        for opponent in ("input", "gan"):
            a, b = s["fusion"], s[opponent]
            x, y = (sum(a), sum(b)) if index is None else (a[index], b[index])
            for group in (cond, "all"):
                votes[f"{group}/{region}/{opponent}"]["W" if x < y else "L" if x > y else "T"] += 1
counts = {k:[v[i] for i in "WTL"] for k,v in votes.items()}
assert counts == data["counts_WTL"]
pilot = json.loads((repo / "logs/runs/sunny-final-six-v1/matrix.json").read_text())
overlap = Counter()
for p in pilot:
    new = cells[p["frame"], p["condition"]]["sums"]
    for k in keys:
        old = p["scores"][k]["output_abs_error_sum"]
        if [old["inside"], old["outside"]] == new[k]:
            overlap[k] += 1
print(json.dumps(dict(counts=counts, whole_MAE={k:mean(v) for k,v in maes.items()},
                      identical_pilot_scores=dict(overlap)), indent=2))
