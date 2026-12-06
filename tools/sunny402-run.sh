#!/bin/bash
set -eu
cd "$HOME/elesim-image-test"
out=logs/runs/sunny-main402-v1
mkdir -p "$out"
exec 9>"$out/job.lock"
flock -n 9 || exit 1
while [ "$(stat -c %s sunny402-inputs.tar)" -lt 1624732160 ]; do sleep 5; done
tar -xf sunny402-inputs.tar
export PYTHONPATH="$PWD/tools:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
gpu="$HOME/miniconda3/envs/elesim-rl/bin/python"
sha256sum sunny402.py sunny402-run.sh sunny402-manifest.csv configs/sunny*json deraindrop/*.json deraindrop/{generate,predict,model}.py author/weights/gen.pkl artifacts/upstream/sps-2702e4d4/spsbin > "$out/provenance.sha256"
"$gpu" sunny402.py gpu > "$out/gpu.log" 2>&1 &
gpu_pid=$!
trap 'kill "$gpu_pid" 2>/dev/null || true' EXIT
.venv/bin/python sunny402.py cpu 16 > "$out/cpu.log" 2>&1
wait "$gpu_pid"
.venv/bin/python sunny402.py report
