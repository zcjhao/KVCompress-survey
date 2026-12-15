# Native DuoAttention — 25% KV Retention (r = 0.75)

This directory contains the RULER evaluation of the functional PyTorch/Transformers DuoAttention implementation at a nominal 75% KV compression ratio (25% retention). Retrieval heads retain the full history, while streaming heads retain 128 sink tokens and the most recent 256 tokens in physically separate KV caches.

## Experimental setup

| Setting | Value |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct` |
| GPU | 1 × NVIDIA A100-SXM4-80GB (RunPod) |
| Precision | BF16 |
| Compression ratio | 0.75 |
| Prefill chunk size | 512 tokens |
| Dataset | `Jhc6880/ruler-long` |
| Dataset revision | `deda02ec4c98e4cd6197f4738b03a1070767abf1` |
| Evaluation | RULER, 13 tasks, seed 0 |

## Results

| Context | Samples | RULER accuracy | Mean physical KV retention | Mean KV storage (GB) | Peak allocated memory (GB) |
|---|---:|---:|---:|---:|---:|
| 32K | 650 | 42.60% | 24.74% | 1.041 | 17.594 |
| 64K | 650 | 35.05% | 24.67% | 2.096 | 19.246 |
| 128K | 260 | 7.92% | 24.83% | 4.224 | 22.731 |

The values come from the archived `summary.json` files. Memory is reported in decimal GB. The 32K evaluation resumed after a 13-example spot check (one example per task), processing the remaining 637 examples in the second invocation, for 650 examples in total.

Physical KV retention is close to the target at all three lengths, but the 25% budget incurs substantial accuracy loss relative to the matched full-cache control, particularly at 128K.

## Archived artifacts

Each `ruler*_Llama-3.1-8B-Instruct_duoattention_native_r0.75_s0_chunk512/` directory contains:

- `summary.json`: aggregate and per-task accuracy, memory metrics, and environment details.
- `predictions.jsonl`: per-sample predictions and scores.
- `run_config.json`: evaluation configuration.
- `invocations.jsonl`: invocation history and sample counts.

The matched full-cache controls and 50% KV results are in [`../duoattention_r0.5/`](../duoattention_r0.5/). The joint throughput benchmark for both KV budgets is in [`../duoattention_throughput/`](../duoattention_throughput/).

## Reproduction

From the repository root, with the locked dependencies installed, a CUDA GPU, and access to the Llama model:

```bash
export HF_HOME=/path/to/persistent/hf
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m native_methods.duoattention.runner --mode native \
  --context-length 32768 --per-task 50 --compression-ratio 0.75 \
  --chunk-size 512 --out /path/to/new-ruler-results
```

For 64K, use `--context-length 65536 --per-task 50`; for 128K, use `--context-length 131072 --per-task 20`. Use a new output directory to preserve the archived results.

## Interpretation

This is a functional implementation, not the official optimized DuoAttention inference kernel. Timing and throughput ratios are measured against its own matched full-cache control, which is slower than stock Hugging Face, and are excluded from cross-method speed comparisons. The peak-memory values above are from RULER evaluations and should not be treated as directly paired measurements against the fixed-length synthetic benchmark.

See the [DuoAttention method report](../../reports/duoattention-method-report.md) for the full accuracy analysis, baseline comparison, reproduction details, and performance limitations.
