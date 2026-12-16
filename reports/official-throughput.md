# Batch throughput with each method's official code

How much decode throughput each method gains by fitting a larger batch on one GPU. This is the
capacity side of the speed story: at batch 1 (see `official-duoattention-kivi-efficiency.md` and
`snapkv-official-report.md`) the methods are about as fast as, or slower than, their full cache.

**Compare each method only with its own full cache.** The three harnesses differ (static cache vs.
dynamic cache, Transformers 4.43 vs. 5.2, decode loop), so absolute tokens/s are not comparable
across methods. KIVI's decode step in particular is about 80 ms at batch 1, against 30–35 ms in the
other two harnesses.

## What we ran

- 1× A100-SXM4-80GB (GCP Spot, us-east5-a), Llama-3.1-8B-Instruct FP16, synthetic prompts
  (throughput does not depend on the prompt content). 32K, 64K and 128K prompt tokens.
  Batch 1, 2, 4, … until the batch runs out of memory. Each batch is the same prompt repeated.
- **DuoAttention** ([mit-han-lab/duo-attention@fe93c31](https://github.com/mit-han-lab/duo-attention/tree/fe93c314ae87306ef6629dc16713250b4718ffe7)):
  `scripts/bench_duoattention_official_batch.py`, the upstream static KV cache with a batch dimension.
  Prefill is chunked (the chunk shrinks as the batch grows), so the largest batch is set by cache memory.
  Configs: full (sparsity 0, same code path), 50% and 25% retrieval heads (sparsity 0.5 / 0.75, the accuracy budgets).
- **KIVI** ([jy-yuan/KIVI@876b4d2](https://github.com/jy-yuan/KIVI/tree/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6)):
  `scripts/bench_kivi_official.py` (adapted from KIVI's `mem_spd_test.py`), group 32, residual 128.
  Configs: FP16 (stock `LlamaForCausalLM`, flash-attention-2, dynamic cache), KIVI-4, KIVI-2. 64 decode steps.
- **SnapKV** (selection code of [FasterDecoding/SnapKV@e216ddc](https://github.com/FasterDecoding/SnapKV/tree/e216ddc84c5bd210378cbdbbba12ba02102aa640),
  ported to Transformers 5.2 in `scripts/snapkv_official/`): `scripts/bench_snapkv_official.py`.
  Configs: full cache, 75%, 50%, 25% and 10% of the prompt kept. 64 decode steps.

Tokens/s = batch × 1000 / TPOT (decode only; prefill is not counted).

### Two prefill modes for KIVI and SnapKV

KIVI's and SnapKV's benches prefill the whole batch in **one pass**. At large batches they run out of
memory on prefill activations (KIVI asks for 14 GiB for one MLP activation at 8 × 32K) while the
compressed cache would still fit: KIVI-2 at 8 × 32K holds only 6.5 GB of cache. So we report two runs:

| Run | Prefill | What limits the batch | Raw data |
|---|---|---|---|
| **As-run** (`run_throughput_official.sh`) | whole batch in one pass, as the upstream benches do | prefill activations (≈ 256K prompt tokens per pass) | `methods/<m>_official/throughput[-sweep]_…/` |
| **Replicate-prefill** (`run_throughput_official_replicated.sh`) | prefill one sequence, then copy its (compressed) cache to the batch | cache memory | `methods/<m>_official/throughput-replicated_…/` |

A real server would prefill requests one at a time or in chunks, so **replicate-prefill is the fairer
capacity number.** Decode is identical in both modes. DuoAttention already chunks its prefill, so it
has only the as-run sweep.

## Headline: best throughput vs. own full cache

Best decode tokens/s over all batch sizes that fit, divided by the same for the method's full cache
at the same length. The max batch that fits is in parentheses (method / full).

| Method, cache kept | 32K | 64K | 128K | Run |
|---|---:|---:|---:|---|
| DuoAttention 50% heads | **1.81×** (16 / 8) | **1.84×** (8 / 4) | **1.86×** (4 / 2) | as-run (chunked prefill) |
| DuoAttention 25% heads | **3.26×** (32 / 8) | **3.48×** (16 / 4) | **3.52×** (8 / 2) | as-run (chunked prefill) |
| KIVI-4 | 1.30× (8 / 4) | 1.28× (4 / 2) | 1.13× (2 / 1) | as-run |
| KIVI-4 | **1.55×** (32 / 4) | **1.53×** (16 / 2) | **1.47×** (8 / 1) | replicate-prefill |
| KIVI-2 | 1.55× (8 / 4) | 1.38× (4 / 2) | 1.08× (2 / 1) | as-run |
| KIVI-2 | **1.92×** (32 / 4) | **1.84×** (16 / 2) | **1.82×** (8 / 1) | replicate-prefill |
| SnapKV 75% kept | 1.20× (4 / 4) | 1.19× (2 / 2) | 1.20× (1 / 1) | as-run |
| SnapKV 75% kept | **1.29×** (16 / 8) | **1.27×** (8 / 4) | **1.31×** (4 / 2) | replicate-prefill |
| SnapKV 50% kept | 2.01× (8 / 4) | 2.00× (4 / 2) | 1.99× (2 / 1) | as-run |
| SnapKV 50% kept | **2.00×** (16 / 8) | **1.97×** (8 / 4) | **1.92×** (4 / 2) | replicate-prefill |
| SnapKV 25% kept | 2.73× (8 / 4) | 2.71× (4 / 2) | 2.70× (2 / 1) | as-run |
| SnapKV 25% kept | **3.48×** (32 / 8) | **3.95×** (16 / 4) | **3.89×** (8 / 2) | replicate-prefill |
| SnapKV 10% kept | 2.75× (8 / 4) | 2.75× (4 / 2) | 2.67× (2 / 1) | as-run |
| SnapKV 10% kept | **8.13×** (128 / 8) | **7.87×** (64 / 4) | **9.53×** (32 / 2) | replicate-prefill |

What this says:

- **Every method turns its memory saving into throughput once the batch can grow.** The gain roughly
  follows the batch it can fit: DuoAttention 25% fits 4× the batch and gets about 3.5×; SnapKV 25% fits
  4× and gets about 3.5–3.9×.
- **The gain is smaller than the batch ratio**, because per-step cost grows with batch × context.
  SnapKV 10% at 32K peaks at batch 64 (816 tok/s) and drops at batch 128 (446 tok/s): there the
  decode step is no longer at the fixed per-step floor and the attention over 128 × 3.3K tokens dominates.
- **KIVI gains least per byte saved.** KIVI-2 stores about 5× fewer bytes and fits 8× the batch of FP16,
  but only reaches about 1.8–1.9×: its dequantize-and-attend kernels make each step slower as the batch
  grows (32K: 12 tok/s at batch 1, 95 at batch 32, i.e. about 340 ms per step).
- **The as-run KIVI and SnapKV numbers understate capacity.** One-pass prefill caps the batch at about
  256K total prompt tokens whatever the cache size, which is why SnapKV 25% and 10% look the same there.

## Full tables

Decode tokens/s. OOM = out of memory; blank = not run (the sweep stops at the first batch where every
length is OOM).

### DuoAttention (as-run, chunked prefill)

| 32K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---|---:|---:|---:|---:|---:|---:|
| full | 34 | 66 | 127 | 196 | OOM |  |
| 50% heads | 28 | 53 | 107 | 211 | 356 | OOM |
| 25% heads | 28 | 54 | 107 | 216 | 415 | 640 |

| 64K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---|---:|---:|---:|---:|---:|---:|
| full | 34 | 64 | 98 | OOM |  |  |
| 50% heads | 28 | 54 | 107 | 181 | OOM |  |
| 25% heads | 28 | 54 | 111 | 196 | 343 | OOM |

| 128K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---|---:|---:|---:|---:|---:|---:|
| full | 33 | 49 | OOM |  |  |  |
| 50% heads | 28 | 54 | 91 | OOM |  |  |
| 25% heads | 28 | 54 | 106 | 173 | OOM |  |

### KIVI, as-run (one-pass prefill)

| 32K | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| FP16 | 25 | 41 | 49 | OOM |  |
| KIVI-4 | 13 | 25 | 48 | 64 | OOM |
| KIVI-2 | 12 | 24 | 48 | 77 | OOM |

| 64K | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| FP16 | 21 | 25 | OOM | OOM |  |
| KIVI-4 | 12 | 24 | 31 | OOM | OOM |
| KIVI-2 | 12 | 24 | 34 | OOM | OOM |

| 128K | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| FP16 | 12 | OOM | OOM | OOM |  |
| KIVI-4 | 10 | 14 | OOM | OOM | OOM |
| KIVI-2 | 9 | 13 | OOM | OOM | OOM |

### KIVI, replicate-prefill

| 32K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 25 | 41 | 49 | OOM |  |  |  |
| KIVI-4 | 12 | 24 | 48 | 64 | 72 | 76 | OOM |
| KIVI-2 | 12 | 24 | 48 | 76 | 85 | 95 | OOM |

| 64K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 21 | 25 | OOM | OOM |  |  |  |
| KIVI-4 | 12 | 24 | 31 | 35 | 38 | OOM | OOM |
| KIVI-2 | 12 | 24 | 34 | 43 | 45 | OOM | OOM |

| 128K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 12 | OOM | OOM | OOM |  |  |  |
| KIVI-4 | 10 | 14 | 17 | 18 | OOM | OOM | OOM |
| KIVI-2 | 9 | 13 | 19 | 23 | OOM | OOM | OOM |

The FP16 control runs out of memory at the same batch in both modes. That is a decode-time limit of
the Transformers 4.43 tuple cache KIVI pins: every step concatenates a new copy of the cache, so the
peak is about twice the cache (8 × 32K: 2 × 34 GB + 16 GB of weights). A static cache would fit more
(DuoAttention's full-cache control fits batch 8 at 32K), so the KIVI ratios are against the baseline
in KIVI's own environment, not against the best possible FP16 setup.

### SnapKV, as-run (one-pass prefill)

| 32K | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| full | 30 | 58 | 85 | OOM | OOM |
| 75% kept | 30 | 58 | 102 | OOM | OOM |
| 50% kept | 30 | 57 | 119 | 171 | OOM |
| 25% kept | 30 | 58 | 117 | 233 | OOM |
| 10% kept | 31 | 59 | 116 | 234 | OOM |

| 64K | B=1 | B=2 | B=4 | B=8 |
|---|---:|---:|---:|---:|
| full | 30 | 43 | OOM | OOM |
| 75% kept | 30 | 51 | OOM | OOM |
| 50% kept | 30 | 58 | 86 | OOM |
| 25% kept | 30 | 59 | 117 | OOM |
| 10% kept | 30 | 59 | 118 | OOM |

| 128K | B=1 | B=2 | B=4 |
|---|---:|---:|---:|
| full | 22 | OOM | OOM |
| 75% kept | 26 | OOM | OOM |
| 50% kept | 30 | 43 | OOM |
| 25% kept | 31 | 59 | OOM |
| 10% kept | 30 | 58 | OOM |

### SnapKV, replicate-prefill

| 32K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 | B=128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 30 | 56 | 85 | 100 | OOM |  |  |  |
| 75% kept | 29 | 58 | 102 | 128 | 129 | OOM |  |  |
| 50% kept | 30 | 57 | 115 | 169 | 201 | OOM |  |  |
| 25% kept | 30 | 57 | 112 | 226 | 334 | 349 | OOM |  |
| 10% kept | 29 | 57 | 113 | 230 | 448 | 702 | 816 | 446 |

| 64K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 | B=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 29 | 43 | 51 | OOM |  |  |  |
| 75% kept | 30 | 51 | 64 | 65 | OOM |  |  |
| 50% kept | 29 | 57 | 85 | 101 | OOM |  |  |
| 25% kept | 29 | 57 | 114 | 169 | 202 | OOM |  |
| 10% kept | 29 | 57 | 115 | 223 | 382 | 402 | 325 |

| 128K | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---|---:|---:|---:|---:|---:|---:|
| full | 22 | 25 | OOM |  |  |  |
| 75% kept | 26 | 32 | 33 | OOM |  |  |
| 50% kept | 29 | 42 | 48 | OOM |  |  |
| 25% kept | 30 | 57 | 85 | 98 | OOM |  |
| 10% kept | 29 | 56 | 114 | 193 | 240 | 192 |

## Changes to our scripts (upstream code untouched)

- `run_throughput_official.sh`: SnapKV also at 10% kept (the kvpress accuracy budget).
- `bench_kivi_official.py` (`--replicate_prefill`) and `bench_snapkv_official.py` (`--replicate-prefill`):
  prefill one sequence and copy its cache to the batch. `bench_snapkv_official.py` also skips a
  (length, config) at larger batches once a smaller batch ran out of memory.
- `run_throughput_official_replicated.sh`: the replicate-prefill sweep for KIVI and SnapKV, batch up to 128.
- `summarize_throughput_official.py`: raw output → `summary.json` (GB = 10⁹ bytes; `ttft_s`, `tpot_ms`,
  `decode_tokens_per_s`, `kv_cache_gb`, `peak_memory_gb`, `batch_size`) and the tables above.
  KIVI's as-run sweep goes to `throughput-sweep_…` because `throughput_…` already holds the earlier
  32K-only FP16 vs. KIVI-2 run.

Cost: the as-run sweep took 61 min and the replicate-prefill sweep 50 min on one Spot A100-80GB.
