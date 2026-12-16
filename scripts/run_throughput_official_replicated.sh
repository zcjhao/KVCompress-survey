#!/usr/bin/env bash
# Decode-capacity variant of run_throughput_official.sh for KIVI and SnapKV.
# Their benches prefill the whole batch in one pass, so at large batches they run out of memory on
# prefill activations (e.g. KIVI asks for 14 GiB at 8 x 32K) long before the compressed cache fills
# the GPU. Here each config prefills ONE sequence and copies its cache to the batch (the prompts are
# identical anyway), so the largest batch is set by cache memory. TTFT is the single-sequence prefill.
# DuoAttention's bench already chunks prefill (chunk shrinks with the batch), so it is not rerun.
# Writes results/throughput_official_replicated/{kivi,snapkv}/.
set -o pipefail
R=$PWD; O=$R/results/throughput_official_replicated; mkdir -p $O/kivi $O/snapkv
MODEL=$HOME/duo-attention/models/Llama-3.1-8B-Instruct
BS="1 2 4 8 16 32 64 128"

for M in fp16 kivi4 kivi2; do for B in $BS; do
  $HOME/miniforge3/envs/kivi/bin/python scripts/bench_kivi_official.py --mode $M --bs $B --model $MODEL \
    --decode_steps 64 --replicate_prefill --out $O/kivi/$M.jsonl > $O/kivi/${M}_bs$B.log 2>&1
  if [ "$(tail -n 3 $O/kivi/$M.jsonl | grep -c '"OOM"')" = 3 ]; then break; fi
done; done

.venv/bin/python scripts/bench_snapkv_official.py --model $MODEL --lengths 32768 65536 131072 --ratios 0.25 0.5 0.75 0.9 \
  --batch-sizes $BS --decode-tokens 64 --repeats 1 --replicate-prefill --out $O/snapkv > $O/snapkv/run.log 2>&1
echo "ALL_DONE $(date -u +%FT%TZ)"
