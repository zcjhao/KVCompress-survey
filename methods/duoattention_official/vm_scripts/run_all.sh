#!/usr/bin/env bash
# Six runs, exactly as scripts/efficiency.sh invokes benchmark_static.py.
source ~/miniforge3/etc/profile.d/conda.sh; conda activate duo
cd ~/duo-attention
PAT=attn_patterns/Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10
M=Llama-3.1-8B-Instruct
mkdir -p ~/logs
for L in 32768 65536 131072; do
  for S in 0 0.5; do
    OUT=outputs/efficiency/$M/gen_ctx=${L}_sparsity=${S}_chunk_size=32000
    echo "=== L=$L S=$S start $(date -u +%FT%TZ)"
    python eval/efficiency/benchmark_static.py --model_name models/$M --max_length $L \
      --attn_load_dir $PAT --output_dir $OUT --seed 42 --sparsity $S --prefilling_chunk_size 32000 \
      > ~/logs/ctx${L}_sp${S}.log 2>&1
    echo "=== L=$L S=$S exit=$? end $(date -u +%FT%TZ)"
  done
done
echo ALL_DONE
