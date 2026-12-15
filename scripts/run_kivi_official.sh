#!/usr/bin/env bash
# KIVI efficiency runs (needs setup_kivi_official.sh; model at ~/duo-attention/models/Llama-3.1-8B-Instruct).
# Run from the repo root. Writes results/kivi_official/{latency,throughput}/*.jsonl and logs.
set -o pipefail
PY=$HOME/miniforge3/envs/kivi/bin/python
O=results/kivi_official; mkdir -p $O/latency $O/throughput
# batch 1, 32K/64K/128K
for M in fp16 kivi4 kivi2; do
  $PY scripts/bench_kivi_official.py --mode $M --out $O/latency/$M.jsonl > $O/latency/$M.log 2>&1
done
# batch sweep at 32K
for M in fp16 kivi2; do for B in 1 2 4 8; do
  $PY scripts/bench_kivi_official.py --mode $M --bs $B --lengths 32768 --decode_steps 64 --out $O/throughput/$M.jsonl > $O/throughput/${M}_bs$B.log 2>&1
done; done
