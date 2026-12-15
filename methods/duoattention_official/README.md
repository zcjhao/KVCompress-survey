# DuoAttention, official implementation: speed and memory

Write-up, tables and deviations: [`reports/official-duoattention-kivi-efficiency.md`](../../reports/official-duoattention-kivi-efficiency.md).

- `latency_Llama-3.1-8B-Instruct_duoattention-official/summary.json`: batch 1, lengths 32K/64K/128K,
  sparsity 0 (full-cache control) and 0.5. GB = 10⁹ bytes, `ttft_s` = prefill time, `tpot_ms` = decode time per token.
- `.../raw/ctx<L>_sparsity<S>/`: `benchmark_result.txt` (as written by `eval/efficiency/benchmark_static.py`, MiB and ms) and stdout.
- `.../rerun_idle_cpu/`: the 32K/64K runs repeated on an idle CPU (match within 1%).
- `env.txt`: commits, GPU, driver, host. Packages: `requirements-duoattention-official.lock.txt`.
- How it was run: `setup_duoattention_official.sh`, `scripts/run_duoattention_official.sh`.
