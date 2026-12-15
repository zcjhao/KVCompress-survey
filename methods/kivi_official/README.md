# KIVI, official implementation: speed and memory

Write-up, tables and deviations: [`reports/official-duoattention-kivi-efficiency.md`](../../reports/official-duoattention-kivi-efficiency.md).

- `latency_Llama-3.1-8B-Instruct_kivi-official/summary.json`: batch 1, lengths 32K/64K/128K, FP16 vs KIVI-4 vs KIVI-2
  (group 32, residual 128). GB = 10⁹ bytes, `ttft_s` = prefill time, `tpot_ms` = decode time per token.
- `throughput_Llama-3.1-8B-Instruct_kivi-official/summary.json`: 32K, batch 1/2/4/8, FP16 vs KIVI-2.
- `*/raw/`: per-config jsonl (MiB, ms) and logs from `scripts/bench_kivi_official.py`.
- `env.txt`: KIVI commit and setup notes. Packages: `requirements-kivi-official.lock.txt`.
- How it was run: `setup_kivi_official.sh`, `scripts/run_kivi_official.sh`.
