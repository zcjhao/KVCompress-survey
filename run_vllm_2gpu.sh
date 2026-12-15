#!/usr/bin/env bash
# run_vllm.sh on a 2-GPU pod: the same experiments, each still on ONE GPU (results stay comparable with
# the single-A100 runs), but BF16 runs on GPU 0 while FP8 runs on GPU 1. Same GPU-hours, about half the wall time.
#   bash run_vllm_2gpu.sh
# Resumable like run_vllm.sh: after an interruption, run it again. Never powers the machine off.
set -euo pipefail
cd "$(dirname "$0")"
source .venv-vllm/bin/activate
mkdir -p results
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # so CUDA's GPU 1 is NVML's GPU 1 (energy readings)
export VLLM_LOGGING_LEVEL=INFO
[[ "$(nvidia-smi -L | wc -l)" -ge 2 ]] || { echo "Needs 2 GPUs; use run_vllm.sh"; exit 1; }

exec > >(tee -a results/run_vllm_2gpu.log) 2>&1
echo "=== vllm 2gpu started $(date -u) ==="
cd scripts

# Smoke tests on GPU 0 first; this also downloads the model once, before the two lanes start.
CUDA_VISIBLE_DEVICES=0 python vllm_ruler.py --context-length 32768 --per-task 1
CUDA_VISIBLE_DEVICES=0 python vllm_throughput.py --kv-cache-dtype fp8 --lengths 32768 --batch-sizes 1 2 \
  --output-tokens 16 --out ../results/smoke

# Two lanes in parallel. Throughput sweeps start together so BF16 and FP8 run under the same conditions.
( export CUDA_VISIBLE_DEVICES=0
  python vllm_throughput.py --kv-cache-dtype auto
  python vllm_ruler.py --context-length 32768 --per-task 50
) > ../results/run_vllm_gpu0.log 2>&1 &
lane0=$!
( export CUDA_VISIBLE_DEVICES=1
  python vllm_throughput.py --kv-cache-dtype fp8
  python vllm_ruler.py --context-length 32768 --per-task 50 --kv-cache-dtype fp8
) > ../results/run_vllm_gpu1.log 2>&1 &
lane1=$!
echo "lanes running: GPU 0 (BF16) pid $lane0 -> results/run_vllm_gpu0.log, GPU 1 (FP8) pid $lane1 -> results/run_vllm_gpu1.log"

status=0
wait $lane0 || { echo "GPU 0 lane FAILED, see results/run_vllm_gpu0.log"; status=1; }
wait $lane1 || { echo "GPU 1 lane FAILED, see results/run_vllm_gpu1.log"; status=1; }

cd ..
python scripts/vllm_report.py --root results || true
echo "=== vllm 2gpu finished $(date -u), status $status ==="
exit $status
