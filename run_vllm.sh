#!/usr/bin/env bash
# Every vLLM experiment for issue #6, then power the VM off. Run inside tmux from the project root,
# after setup_vllm.sh and `hf auth login`:
#   bash run_vllm.sh
#   NO_SHUTDOWN=1 bash run_vllm.sh      # keep the VM running afterwards (e.g. on RunPod, where poweroff ends the pod)
#   SKIP_FP8_RULER=1 bash run_vllm.sh   # skip the optional FP8 accuracy check (saves ~45 min)
#
# Every step resumes where it stopped, so after a Spot preemption run the same command again
# (or RUN="bash run_vllm.sh" with infra/supervise.sh). About 4 A100-hours in total.
set -euo pipefail
cd "$(dirname "$0")"
source .venv-vllm/bin/activate
mkdir -p results

# Check the environment works before the power-off trap is set.
python -c "import vllm, datasets; print('vllm', vllm.__version__)"

if [[ "${NO_SHUTDOWN:-0}" != "1" ]]; then
  trap 'echo "Powering off"; sudo poweroff' EXIT
fi

exec > >(tee -a results/run_vllm.log) 2>&1
echo "=== vllm started $(date -u) ==="
cd scripts
export VLLM_LOGGING_LEVEL=INFO

# 1. Smoke tests: 1 example per task (reused by the full runs), and a 2-point throughput check.
python vllm_ruler.py --context-length 32768 --per-task 1
python vllm_throughput.py --kv-cache-dtype fp8 --lengths 32768 --batch-sizes 1 2 --output-tokens 16 \
  --out ../results/smoke

# 2. Accuracy: full-cache RULER-32K in vLLM vs kvpress (88.7%), same 650 examples.
python vllm_ruler.py --context-length 32768 --per-task 50

# 3. Throughput and KV capacity, full cache vs FP8, batch sweep at 32K/64K/128K.
python vllm_throughput.py --kv-cache-dtype auto
python vllm_throughput.py --kv-cache-dtype fp8

# 4. Optional: vLLM's own FP8 cache on RULER-32K vs our emulation (89.2%).
[[ "${SKIP_FP8_RULER:-0}" == "1" ]] || python vllm_ruler.py --context-length 32768 --per-task 50 --kv-cache-dtype fp8

cd ..
python scripts/vllm_report.py
echo "=== vllm finished $(date -u) ==="
