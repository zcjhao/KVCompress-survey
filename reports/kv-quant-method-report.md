# KV-cache quantization: FP8, KIVI-4, KIVI-2

Llama-3.1-8B-Instruct, RULER (13 tasks) at 32K, 64K and 128K, on the same examples as the
[baseline](../baselines/README.md): 50 per task at 32K and 64K (650 examples), 20 per task at 128K
(260). Runs are in `methods/fp8_r0.5`, `methods/kivi_r0.75` and `methods/kivi_r0.875`, each with
`summary.json` and per-example `predictions.jsonl`.

## Methods

Quantization keeps every token and stores each one in fewer bits. Eviction methods like SnapKV
and DuoAttention instead drop tokens or heads. The code is in `scripts/kv_quant.py`, `scripts/presses/fp8.py` and
`scripts/presses/kivi.py`.

| Method | Run folder | Storage | KV size vs BF16 (measured) |
|---|---|---|---|
| FP8 | `fp8_r0.5` | E4M3, scale fixed at 1.0 (as vLLM `kv_cache_dtype="fp8"` without calibration) | 50% |
| KIVI-4 | `kivi_r0.75` | int4: keys quantized per channel, values per token, group size 32, last 128 tokens kept in BF16 | 31% |
| KIVI-2 | `kivi_r0.875` | Same as KIVI-4 at int2 | 19% |

The run folder names use the nominal saving (4 bits = 0.75), so they line up with eviction ratios.
The measured sizes are larger than nominal because they include the per-group scales and zero
points and the BF16 residual. `cache_bytes()` counts all of these, so the KV sizes below are the
real stored bytes.

## Accuracy

Overall RULER accuracy (%) and the KV cache after prefill:

| | 32K | 64K | 128K | KV at 128K |
|---|---|---|---|---|
| Baseline (BF16) | 88.7 | 86.7 | 77.3 | 17.0 GB |
| FP8 | 89.2 | 86.3 | 76.8 | 8.5 GB |
| KIVI-4 | 89.2 | 86.5 | 78.0 | 5.3 GB |
| KIVI-2 | 86.1 | 80.4 | **64.2** | 3.2 GB |

**FP8 and KIVI-4 lose nothing measurable at any length.** Every difference from the baseline is
within about one standard error: roughly ±1.3 points overall at 32K and 64K and ±2.6 points at 128K.

**KIVI-2 degrades, and more as the context grows:** −2.6, −6.3 and −13.1 points.

### Where KIVI-2 fails

Per task (%), baseline / KIVI-2. Only the tasks that change are shown:

| Task | 32K | 64K | 128K |
|---|---|---|---|
| niah_multikey_2 | 100 / 94 | 96 / 94 | 95 / **35** |
| niah_multikey_3 | 98 / 82 | 100 / **56** | 70 / **5** |
| niah_multiquery | 98 / 97.5 | 98.5 / 98.5 | 100 / 91 |
| vt | 99.2 / 94.8 | 96.8 / 88.4 | 70 / 66 |
| qa_1 | 82 / 80 | 90 / 72 | 75 / 80 |

The loss is concentrated in multi-key needle retrieval. In niah_multikey_3, the haystack is full
of UUID keys that look alike, and the model must return the UUID value paired with one of them.

- **It is not noise.** At 128K, a per-task score has a standard error of about 10 points (20
  examples). The drop on niah_multikey_3 is 14/20 → 1/20 on the same examples (Fisher exact
  p ≈ 2×10⁻⁵), and on niah_multikey_2 it is 19/20 → 7/20 (p ≈ 7×10⁻⁵). The drop also grows steadily with
  length, from 98 to 82 to 56 to 5 for niah_multikey_3.
- **The failures are near misses.** KIVI-2 still answers with a UUID, but often the wrong one or a
  corrupted copy of the right one. For example, `4f7dae28-f549-…` instead of `4f7dae28-f271-…`, and
  `5c9f84ce-33e7-448b-…` instead of `5c9f85c3-33e7-4486-…`. Some answers are invented
  (`4e4a2a5c-…-4a1a3a3a3a3a`). At 2 bits, each key channel has only 4 levels, which is apparently too coarse to
  tell apart many near-identical keys or to copy a 36-character string exactly.
- **Tasks that need only one fact survive.** niah_single_1, the QA tasks and fwe barely move.

This task is also the hardest one for the eviction methods. At 128K, niah_multikey_3 is 10%
for kvpress SnapKV r=0.5, 30% for DuoAttention r=0.5 and 65% for official, query-aware SnapKV at 50%
kept (from those methods' own branches and PRs #7 and #8; see below).

## Speed, memory and energy

Medians on RULER. TTFT is time to first token and TPOT is time per output token. Peak memory is the
GPU peak, including the 16 GB of weights. Energy is GPU energy per example.

| 128K | TTFT | TPOT | Peak memory | Energy / example |
|---|---|---|---|---|
| Baseline | 33.3 s | 46.9 ms | 48.9 GB | 13.3 kJ |
| FP8 | 33.5 s | 80.1 ms | 40.3 GB | 13.8 kJ |
| KIVI-4 | 34.1 s | 245.7 ms | 37.1 GB | 15.2 kJ |
| KIVI-2 | 34.1 s | 243.0 ms | 34.9 GB | 15.5 kJ |

Latency sweep (random tokens, 128 decode tokens, median of 3), TPOT in ms:

| Context | Baseline | FP8 | KIVI-4 | KIVI-2 |
|---|---|---|---|---|
| 4K | 34.0 | 26.1 | 30.5 | 31.0 |
| 16K | 33.5 | 26.1 | 46.4 | 46.1 |
| 32K | 33.7 | 32.7 | 75.5 | 75.0 |
| 64K | 33.6 | 48.6 | 132.4 | 131.5 |
| 128K | 47.5 | 81.1 | 246.8 | 244.3 |

- **Memory saving is real.** At 128K, peak memory drops by 8.6 GB with FP8, 11.8 GB with KIVI-4 and
  14.0 GB with KIVI-2.
- **Decoding is slower, and this is a limitation of our implementation, not of quantization.** For each
  new token, our cache dequantizes the whole history back to BF16 in PyTorch, then runs standard
  attention. That cost grows with context length, so KIVI decodes 5× slower than the baseline at
  128K. KIVI's paper uses fused CUDA kernels that compute attention directly on the packed values,
  which makes decoding faster than BF16. FP8 needs only one type conversion, so it costs less, and
  it is faster than the baseline up to 16K. Don't read these TPOT numbers as the methods' real
  speed. Compare memory and accuracy across methods, not decoding speed.
- **TTFT barely changes.** Prefill runs in BF16, and the cache is quantized afterwards.
- **Energy per example is up to 16% higher** for the same reason: decoding takes longer.

## Comparison with eviction at the same memory

Eviction numbers are taken from the SnapKV branch (`snapkv`), the official-SnapKV PR (#7) and the
DuoAttention PR (#4). All use the same 260 examples at 128K; the baseline scores 77.3.

| 128K | KV kept | RULER |
|---|---|---|
| KIVI-4 | 31% | 78.0 |
| SnapKV, official, question seen (#7) | 50% | 77.7 |
| FP8 | 50% | 76.8 |
| DuoAttention r=0.5 | 50% | 67.7 |
| KIVI-2 | 19% | 64.2 |
| SnapKV, kvpress, question not seen, r=0.25 | 75% | 59.5 |
| SnapKV, kvpress, question not seen, r=0.5 | 50% | 44.4 |

- **KIVI-4 keeps the most accuracy per byte:** baseline accuracy with 31% of the cache.
- **At 50% kept, FP8 and official SnapKV tie with the baseline** (76.8 and 77.7, within the ±2.6-point
  standard error), and both beat DuoAttention (67.7).
- **KIVI-2 at 19%** scores about the same as DuoAttention at 50%, but well below the baseline.
- **Quantization does not depend on the question.** SnapKV matches the baseline only when the question is
  in its observation window at compression time. When the context is compressed before the question
  arrives (kvpress, and any setting where one compressed context serves several questions), it
  falls to 44.4. Quantization keeps every token, so its accuracy is the same either way.

## Serving in vLLM: FP8 KV cache

The harness above runs Hugging Face at batch size 1, where decoding is limited by Python overhead
and by the dequantization in our caches. To see what a quantized cache does in a serving engine,
we ran vLLM, whose KV cache can be stored in FP8 (E4M3, scale 1.0, the same format as
`presses/fp8.py`). vLLM has no KIVI-style int4/int2 cache, so FP8 is the quantized cache we can serve.

Setup: vLLM 0.35.0 (torch 2.14.0+cu132), one A100-SXM4-80GB on RunPod, BF16 weights, prefix
caching off, `gpu_memory_utilization` 0.90. vLLM chose a different attention kernel for each cache:
FlashAttention-2 for BF16 and FlashInfer for FP8. Code: `scripts/vllm_ruler.py`,
`scripts/vllm_throughput.py`, `scripts/vllm_report.py`, run by `run_vllm.sh` in its own environment
(`setup_vllm.sh`, versions in `requirements-vllm.lock.txt`). Results and the full log: `methods/vllm/`.

### vLLM reproduces the harness's accuracy

`vllm_ruler.py` sends vLLM exactly the prompt tokens the kvpress pipeline built for each of the 650
RULER-32K examples. It checked every prompt's length against the baseline's `predictions.jsonl`, and
all 650 matched. Decoding is greedy, with the same stop tokens and output limits. Only the engine
and its kernels differ.

| RULER-32K, 650 examples | kvpress harness | vLLM | Same score per example | Identical output |
|---|---|---|---|---|
| Full cache (BF16) | 88.7 | 88.4 | 99.1% | 94.6% |
| FP8 cache | 89.2 (our emulation) | 88.8 (vLLM's own FP8) | 96.5% | 85.2% |

- **Both differences are well within one standard error** (about ±1.3 points). The harness's
  accuracy numbers carry over to a serving engine.
- **vLLM's FP8 cache confirms our emulation.** It scores within 0.4 points of `kv_quant.py`'s FP8,
  and both match the BF16 baseline.
- **Outputs are not bit-identical, as expected.** Different kernels round BF16 differently, which
  can flip a greedy choice. The examples whose score changed are mostly cwe (4 of 6 for BF16, 18 of
  23 for FP8), the task that is near chance even with the full cache. Every needle task is unchanged.

### Memory: FP8 doubles what fits; it does not lower peak memory

vLLM reserves 90% of the GPU at start-up (75.9 GB in use for both caches) and fills what is left
after the 16 GB of weights with KV-cache blocks. All sizes here are decimal GB (10^9 bytes), as in
the rest of the report; `gpu_memory_used_gb` in `summary.json` is in GiB (70.7). FP8 halves the bytes per token, so the same pool
holds twice as many tokens:

| KV cache | Bytes per token | Pool (tokens) | Pool (GB) | Requests that fit at once: 32K / 64K / 128K |
|---|---|---|---|---|
| BF16 | 128 KiB | 446,976 | 58.6 | 13.6 / 6.8 / 3.4 |
| FP8 | 64 KiB | 879,616 | 57.7 | 26.7 / 13.4 / 6.7 |

### Throughput: FP8 + FlashInfer decodes faster, but long-context requests are dominated by prefill

B requests of L random tokens, submitted together, 128 output tokens each. Decode tok/s is
B × 127 output tokens divided by the time after prefill (the full run's time minus a separate
prefill-only run). \* = more requests than fit in the KV pool at once, so vLLM runs them in waves.

What the decode column measures: vLLM prefills the requests one after another (chunked prefill,
`max_num_batched_tokens=8192`), so in the full run the first requests are already decoding while
later ones still prefill, and in the \* rows the time also includes queueing. The column is therefore
the extra time beyond a prefill-only run, not the speed of a batch with all B requests decoding
together. Each point is a single trial (`repeats=1`); prefill time is linear in batch size to within
about 0.2% (32.2 / 64.3 / 128.7 / 257.5 s at 128K, B = 1 to 8), so the difference is stable.

| Context | Batch | End-to-end output tok/s, BF16 | FP8 | FP8 / BF16 | Decode tok/s, BF16 | FP8 | FP8 / BF16 |
|---|---|---|---|---|---|---|---|
| 32K | 1 | 24.9 | 24.7 | 0.99× | 75 | 82 | 1.10× |
| 32K | 8 | 31.5 | 31.7 | 1.01× | 211 | 326 | 1.54× |
| 32K | 16 | 30.9\* | 31.9 | 1.03× | 188 | 350 | 1.87× |
| 32K | 32 | 30.8\* | 32.4\* | 1.05× | 186 | 428 | 2.30× |
| 64K | 1 | 10.6 | 10.3 | 0.97× | 62 | 74 | 1.18× |
| 64K | 4 | 11.4 | 11.2 | 0.98× | 102 | 170 | 1.67× |
| 64K | 8 | 11.2\* | 11.4 | 1.02× | 88 | 207 | 2.34× |
| 64K | 16 | 11.2\* | 11.3\* | 1.01× | 88 | 201 | 2.28× |
| 128K | 1 | 3.7 | 3.5 | 0.95× | 48 | 63 | 1.32× |
| 128K | 2 | 3.7 | 3.5 | 0.95× | 48 | 92 | 1.92× |
| 128K | 4 | 3.6\* | 3.6 | 1.00× | 39 | 122 | 3.14× |
| 128K | 8 | 3.6\* | 3.6\* | 1.00× | 37 | 131 | 3.51× |

All batch sizes (1, 2, 4, 8, 16, 32 at 32K) are in `methods/vllm/vllm_throughput_*/summary.json`;
`python scripts/vllm_report.py` prints the full table, including GPU energy per output token.

- **End-to-end throughput does not change (0.95× to 1.05×).** With 32K to 128K prompts and 128
  output tokens, prefill takes two-thirds of the time at 32K and batch 1, and 90% to 97% at 128K. Prefill is compute-bound: it doesn't
  depend on how the cache is stored. FP8 prefill is even 5% to 8% slower (FlashInfer vs
  FlashAttention-2); this is the FP8 overhead on A100, which has no FP8 compute, that the reviewer
  told us to expect. Energy per output token is the same within 4%.
- **Decoding is up to 3.5× faster for FP8 + FlashInfer than for BF16 + FlashAttention-2.** The two
  caches ran different attention kernels, so this compares two configurations, not FP8 alone: the
  data can't separate fewer bytes read from the kernel.
  - **At batch 1**, where both caches fit easily, FP8 + FlashInfer decodes 1.1× faster at 32K and
    1.3× at 128K. Fewer bytes per step would explain this (at 128K the BF16 cache, 17 GB, is larger
    than the weights, 16 GB), but so could the kernel.
  - **Capacity is visible at 32K and 64K.** There BF16 decode throughput stops growing, and even
    drops, once the batch exceeds what fits (32K from B = 16, 64K from B = 8), because vLLM runs the
    requests in waves, while FP8 keeps scaling to about twice that batch.
  - **At 128K the gap opens before the BF16 pool is full.** BF16 does not scale from B = 1 to B = 2
    (47.5 → 47.9 tok/s) although both requests fit, and FP8 is already 1.9× ahead at B = 2. So a
    large part of the 3.5× at B = 8 is there before capacity matters.
- **So FP8 (here with FlashInfer) pays off for decode-heavy serving, not for long-prompt, short-answer jobs like RULER.**
  The end-to-end gain approaches the decode gain only when outputs are long compared with prompts.
## Comparison with the KIVI paper

KIVI (Liu et al., ICML 2024) claims that 2-bit KIVI keeps "almost the same quality" on Llama,
Falcon and Mistral while using 2.6× less peak memory (weights included), which allows up to 4×
larger batches and 2.35× to 3.47× higher throughput.

- **Quality: holds for KIVI-4 at every length, and for KIVI-2 only at short context.** KIVI-4
  matches the baseline through 128K. KIVI-2 is close at 32K (−2.6 points) but loses 13.1 points
  at 128K, almost all of it on multi-key retrieval (niah_multikey_3: 70% → 5%). The paper
  evaluated KIVI on much shorter inputs (standard benchmarks and LongBench), which do not test
  exact recall of one of many near-identical keys at 128K. Our result does not contradict the
  paper; it shows where 2 bits stop being enough.
- **Memory: the KV saving reproduces; the 2.6× peak figure depends on batch size.** Our KV cache
  shrinks by 5.3× with KIVI-2 (17.0 → 3.2 GB at 128K; not 8×, because of the per-group scales,
  zero points and the 128-token BF16 residual). Peak memory at batch 1 drops only 1.4×
  (48.9 → 34.9 GB), because the 16 GB of weights don't shrink. The paper's 2.6× is measured at
  large batch, where the KV cache dominates memory.
- **Throughput: the mechanism reproduces in vLLM with FP8; the size of the gain depends on the
  workload.** The paper's speedup comes from fused kernels that compute attention on the packed
  values, plus the larger batch that the memory saving allows. Our PyTorch KIVI cache has no fused
  kernel (it decodes 5× slower than BF16 at 128K), and vLLM has no int2/int4 cache, so we tested the
  same mechanism with FP8's 2× smaller cache. It holds: twice the requests fit, and decoding is up to
  3.5× faster at 128K (FP8 + FlashInfer vs BF16 + FlashAttention-2; see the kernel note above).
  But on long-prompt, short-answer requests, end-to-end throughput does not change, because prefill dominates. The paper's 2.35× to 3.47× was measured on workloads with
  shorter prompts and longer generations, where decoding dominates. KIVI-2's 5.3× smaller cache would
  fit about 2.6× more requests than FP8; the end-to-end gain would still be bounded by prefill on
  workloads like ours.

## Compute

All runs used one NVIDIA A100-SXM4-80GB on RunPod (see `env` in each `summary.json`).

| Runs | GPU-hours |
|---|---|
| RULER, FP8 / KIVI-4 / KIVI-2 at 32K / 64K / 128K (9 runs, time on examples, from `compute_hours`) | 18.6 |
| Latency sweeps, 3 runs (0.27 h of measured runs, from TTFT and TPOT in each `summary.json`, plus model loading) | 0.3 |
| vLLM: setup, smoke tests, RULER-32K (2 runs) and throughput sweeps (2 runs), pod running time on Dec 15 | 3.1 |
| **Total** | **about 22** |

The RULER and latency rows count time spent running examples. The vLLM row is the pod's full running
time, including setup and model downloads (about $6.9 at $2.21/h).

## Contribution and AI-tool use (for the paper)

- **Contribution (Qiongjiu Li):** implemented the KV-cache quantization family (packed FP8, KIVI-4
  and KIVI-2 caches in `scripts/kv_quant.py`, with CPU tests), ran their RULER and latency
  experiments, measured FP8 KV caching in vLLM (accuracy check against the harness, KV capacity
  and throughput vs batch size), and wrote this report.
- **AI-tool use:** Claude Code (Anthropic) was used to write the vLLM benchmark scripts
  (`scripts/vllm_*.py`, `run_vllm*.sh`, `setup_vllm.sh`), to run the vLLM experiments on the GPU pod,
  and to draft the vLLM, KIVI-comparison and compute sections of this report. The code was
  reviewed, and every number comes from our own runs in `methods/`.

## Caveats

- **Hardware.** The runs used one A100-SXM4-80GB on RunPod, not the GCP VM the baseline used. The
  GPU model and the pinned software versions are the same; see `env` in each `summary.json`.
  Accuracy is directly comparable. Treat absolute latency and energy differences of a few percent with care.
- **128K has 20 examples per task.** Overall accuracy has a standard error of about 2.6 points, and
  each per-task score about 10 points. Only large or consistent effects, like the KIVI-2 drop on
  multi-key retrieval, should be read per task at 128K.
- **cwe** is near 0 for every method at 64K and 128K, as in the baseline.
- **Compute.** See [Compute](#compute) above.
