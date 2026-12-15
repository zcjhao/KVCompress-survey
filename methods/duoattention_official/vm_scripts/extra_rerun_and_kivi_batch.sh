while ! grep -q KIVI_ALL_DONE kivi_run.log; do sleep 10; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate duo
cd ~/duo-attention
PAT=attn_patterns/Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10
M=Llama-3.1-8B-Instruct
mkdir -p ~/rerun_logs
for L in 32768 65536; do for S in 0 0.5; do
  OUT=outputs/efficiency_rerun_idle/$M/gen_ctx=${L}_sparsity=${S}_chunk_size=32000
  echo "=== rerun L=$L S=$S start $(date -u +%FT%TZ)"
  python eval/efficiency/benchmark_static.py --model_name models/$M --max_length $L --attn_load_dir $PAT --output_dir $OUT --seed 42 --sparsity $S --prefilling_chunk_size 32000 > ~/rerun_logs/ctx${L}_sp${S}.log 2>&1
  echo "=== rerun exit=$?"
done; done
conda deactivate; cd ~
mkdir -p kivi_batch
for M in fp16 kivi2; do for B in 1 2 4 8; do
  echo "=== batch $M bs=$B start $(date -u +%FT%TZ)"
  ~/miniforge3/envs/kivi/bin/python kivi_bench.py --mode $M --bs $B --lengths 32768 --decode_steps 64 --out kivi_batch/$M.jsonl > kivi_batch/${M}_bs$B.log 2>&1
  echo "=== exit=$?"
done; done
echo EXTRA_DONE
