#!/bin/bash
set -eu
cd "$HOME/elesim-image-test"
out=logs/runs/sunny-five402-v1
mkdir -p "$out"
exec 9>"$out/driver.lock"
flock -n 9 || exit 1
export PYTHONPATH="$PWD:$PWD/tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cpu=.venv/bin/python
ai=.five-models/bin/python
for repo in IDT RaindropClarity; do git -C "upstream/$repo" rev-parse HEAD; done > "$out/commits.txt"
sha256sum sunny_five*.py sunny_five_run.sh author/metrics.py upstream/weights/net_raindrop.pth upstream/weights/RainDrop/DIT/RainDrop_DiT_ddpm.pth.tar > "$out/provenance.sha256"
"$cpu" sunny_five_eval.py prep >"$out/prep.log" 2>&1 &
prep=$!
"$cpu" sunny_five_eval.py extra >"$out/extra.log" 2>&1 &
extra=$!
CUDA_VISIBLE_DEVICES=0 "$ai" sunny_five_eval.py gpu >"$out/gan.log" 2>&1 &
gan=$!
"$cpu" sunny_five_eval.py cpu 10 >"$out/base.log" 2>&1 &
base=$!
CUDA_VISIBLE_DEVICES=0 "$ai" -u sunny_five_ai.py idt >"$out/idt.log" 2>&1 &
idt=$!
# The pilot output is atomic. A failed pilot never launches the big DiT sweep.
first=$(head -1 "$out/keys.txt")
until test -f "artifacts/runs/sunny-five402-v1/clarity/$first.png"; do sleep 5; done
CUDA_VISIBLE_DEVICES=1 "$ai" -u sunny_five_ai.py clarity --shard 1 --nshards 2 >"$out/clarity1.log" 2>&1 &
c1=$!
wait "$idt"
CUDA_VISIBLE_DEVICES=0 "$ai" -u sunny_five_ai.py clarity --shard 0 --nshards 2 >"$out/clarity0.log" 2>&1 &
c0=$!
for pid in "$prep" "$base" "$gan" "$c0" "$c1" "$extra"; do wait "$pid"; done
"$cpu" sunny_five_report.py >"$out/report.log" 2>&1
