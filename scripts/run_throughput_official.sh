#!/usr/bin/env bash
# Batch-throughput sweeps with each method's official code, one A100-80GB, Llama-3.1-8B-Instruct.
# Needs setup_env.sh (SnapKV harness), setup_duoattention_official.sh and setup_kivi_official.sh,
# and the model at ~/duo-attention/models/Llama-3.1-8B-Instruct. Run from the repo root.
# Each sweep: batch 1, 2, 4, 8, 16, 32 at 32K, 64K, 128K, stopping at the first OOM per length.
# Writes results/throughput_official/{duoattention,kivi,snapkv}/ (raw jsonl + logs).
set -o pipefail
R=$PWD; O=$R/results/throughput_official; mkdir -p $O/duoattention $O/kivi $O/snapkv
MODEL=$HOME/duo-attention/models/Llama-3.1-8B-Instruct
BS="1 2 4 8 16 32"

# DuoAttention: full-cache control (sparsity 0) and 50% streaming heads
( cd ~/duo-attention
  for S in 0 0.5 0.75; do   # full control, 50% and 25% full-attention heads (accuracy budgets)
    $HOME/miniforge3/envs/duo/bin/python $R/scripts/bench_duoattention_official_batch.py --sparsity $S \
      --batch-sizes $BS --out $O/duoattention/sp$S.jsonl > $O/duoattention/sp$S.log 2>&1
  done )

# KIVI: FP16 control, KIVI-4, KIVI-2; one process per (mode, batch), all lengths
for M in fp16 kivi4 kivi2; do for B in $BS; do
  $HOME/miniforge3/envs/kivi/bin/python scripts/bench_kivi_official.py --mode $M --bs $B --model $MODEL \
    --decode_steps 64 --out $O/kivi/$M.jsonl > $O/kivi/${M}_bs$B.log 2>&1
  # stop growing the batch once every length is OOM for this mode
  if [ "$(tail -n 3 $O/kivi/$M.jsonl | grep -c '"OOM"')" = 3 ]; then break; fi
done; done

# SnapKV: full-cache control and 75%, 50%, 25%, 10% kept (the #7 latency grid plus the 10% budget from the kvpress accuracy runs), official selection code in the harness env
.venv/bin/python scripts/bench_snapkv_official.py --model $MODEL --lengths 32768 65536 131072 --ratios 0.25 0.5 0.75 0.9 \
  --batch-sizes $BS --decode-tokens 64 --repeats 1 --out $O/snapkv > $O/snapkv/run.log 2>&1
echo "ALL_DONE $(date -u +%FT%TZ)"
