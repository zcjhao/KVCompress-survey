#!/usr/bin/env bash
# DuoAttention efficiency runs, exactly as duo-attention's scripts/efficiency.sh calls benchmark_static.py.
# Needs setup_duoattention_official.sh. Results: ~/duo-attention/outputs/efficiency/<model>/gen_ctx=L_sparsity=S_chunk_size=32000/
# (copied to methods/duoattention_official/latency_Llama-3.1-8B-Instruct_duoattention-official/raw/).
#   LENGTHS="32768 65536" OUT=efficiency_rerun_idle bash scripts/run_duoattention_official.sh   # the idle-CPU rerun
set -o pipefail
LENGTHS=${LENGTHS:-"32768 65536 131072"}; OUT=${OUT:-efficiency}
E=$HOME/miniforge3/envs/duo
cd ~/duo-attention
PAT=attn_patterns/Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10
M=Llama-3.1-8B-Instruct
mkdir -p ~/logs/$OUT
for L in $LENGTHS; do for S in 0 0.5; do
  echo "=== L=$L S=$S start $(date -u +%FT%TZ)"
  $E/bin/python eval/efficiency/benchmark_static.py --model_name models/$M --max_length $L \
    --attn_load_dir $PAT --output_dir outputs/$OUT/$M/gen_ctx=${L}_sparsity=${S}_chunk_size=32000 \
    --seed 42 --sparsity $S --prefilling_chunk_size 32000 > ~/logs/$OUT/ctx${L}_sp${S}.log 2>&1
  echo "=== exit=$? end $(date -u +%FT%TZ)"
done; done
