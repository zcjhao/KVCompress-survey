# Token eviction: official SnapKV, query-aware

This replaces the SnapKV speed numbers in `snapkv-midterm-observations.md`. Those came from kvpress, which
the reviewer ruled out for speed. It also adds accuracy with SnapKV used as in its paper: the question is
in the prompt when tokens are selected.

## What we ran

- **Code.** The selection code of the official repo, [FasterDecoding/SnapKV@e216ddc](https://github.com/FasterDecoding/SnapKV/tree/e216ddc84c5bd210378cbdbbba12ba02102aa640),
  copied unchanged into `scripts/snapkv_official/upstream_snapkv_utils.py` (Apache 2.0).
  Upstream only patches Transformers 4.37, which cannot load Llama-3.1's RoPE scaling (added in 4.43), so
  `scripts/snapkv_official/port.py` wires the same logic into the pinned Transformers 5.2.0 attention.
- **One change from upstream.** Upstream expands GQA's 8 KV heads to 32 before caching, so its cache is
  4x our full-cache baseline. We average the scores of the 4 query heads sharing each KV head before
  pooling and top-k, so the cache keeps 8 KV heads. With one query head per KV head the port is
  bit-identical to upstream (`tests/snapkv_official`).
- **Settings.** Upstream defaults: observation window 32 tokens, average pooling with kernel 5. The budget
  is (1 − ratio) × prompt tokens, as kvpress's `compression_ratio`.
- **Query-aware vs. kvpress.** kvpress compresses the context before the question is appended. Here context
  and question are prefilled together, so the last 32 tokens (the question and answer prefix) choose which
  tokens to keep. Prompts, examples, greedy decoding and scoring are identical to `eval_ruler.py`.
- **Setup.** 1× A100-SXM4-80GB (GCP Spot, us-east5-a), Llama-3.1-8B-Instruct BF16, SDPA, batch size 1,
  PyTorch 2.14.1, Transformers 5.2.0, seed 0.

## Accuracy at 50% of the cache kept (RULER)

| RULER accuracy (%) | 32K | 64K | 128K |
|---|---|---|---|
| Full cache | 88.7 | 86.7 | 77.3 |
| Official SnapKV, query-aware | 88.1 | 86.0 | 77.7 |
| kvpress SnapKV, question not seen | 68.1 | 57.5 | 44.4 |

Query-aware SnapKV is within noise of the full cache at every length (±1.3 points at 32K and 64K, ±2.6 at 128K),
where kvpress SnapKV lost 21, 29 and 33 points. Most of the loss we reported at the midpoint came from compressing before the question,
not from the method. This agrees with the SnapKV paper, which keeps the question in the observation window and
reports accuracy close to the full cache on LongBench.

The tasks kvpress broke recover fully:

| Task, 64K | Full | Official SnapKV | kvpress SnapKV |
|---|---|---|---|
| niah_single_3 (UUID value) | 100 | 100 | 8 |
| niah_multikey_3 (lookalike UUID keys) | 100 | 98 | 30 |
| niah_multikey_2 | 96 | 96 | 38 |
| qa_1 | 90 | 88 | 50 |

At 128K the same holds: `niah_single_3` is 100 (kvpress: 10) and `niah_multikey_3` is 65 against 70 for the
full cache (kvpress: 10).

The caveat: query-aware compression only helps when the question is known at prefill. A cache reused across
different questions (multi-turn chat, prefix caching) is the setting kvpress measures, and there SnapKV loses
much more.

## Speed and memory (batch 1, same script and code path for both modes)

`methods/snapkv_official/latency_Llama-3.1-8B-Instruct_snapkv-official/summary.json`, medians of 3 repeats, 128 decode tokens,
random prompts.

| Context | Mode | KV cache (GB) | Peak memory (GB) | TTFT (s) | TPOT (ms) |
|---|---|---|---|---|---|
| 32K | Full | 4.29 | 24.3 | 3.68 | 33.3 |
| 32K | SnapKV, 50% kept | 2.15 | 22.1 | 3.75 | 34.1 |
| 64K | Full | 8.59 | 32.5 | 10.32 | 32.8 |
| 64K | SnapKV, 50% kept | 4.29 | 28.2 | 10.44 | 33.0 |
| 128K | Full | 17.18 | 48.9 | 33.03 | 46.0 |
| 128K | SnapKV, 75% kept | 12.88 | 44.6 | 33.40 | 38.4 |
| 128K | SnapKV, 50% kept | 8.59 | 40.3 | 33.39 | 33.3 |
| 128K | SnapKV, 25% kept | 4.29 | 36.0 | 33.35 | 33.3 |

- **Memory** falls exactly with the budget: the cache holds (1 − ratio) of the tokens, and peak memory drops
  by the same number of GB.
- **TTFT is unchanged** (+1%): prefill still processes the full prompt; selection adds about 0.4 s at 128K.
- **Decode only speeds up once the cache is large.** At batch 1, Hugging Face decoding has a floor of about
  33 ms per token, set by per-layer kernel launches rather than memory traffic. At 32K and 64K even the full
  cache is under that floor, so evicting tokens changes nothing. At 128K the full cache costs 46 ms; keeping
  50% reaches the floor (1.38× faster) and keeping 25% cannot go further.
- A serving engine with batching and CUDA graphs would lower that floor, so the decode gain there would be
  larger. vLLM has no SnapKV, so this is stated, not measured.

## Compute

About 7 GPU-hours on one A100-80GB, all VM time included: 5.35 h of RULER examples (`compute_hours`: 0.82 at 32K,
2.06 at 64K, 2.48 at 128K), plus the speed benchmark, setup and idle time before shutdown. The VM was preempted once during the 128K run, which resumed from the saved predictions.

## Results files

`methods/snapkv_official/`: the latency summary and, per context length, `predictions.jsonl`, `summary.json` and
`invocations.jsonl`. The `git_commit` in each `env` is `1356b5c` (main); the SnapKV files were added on top before
this branch was committed.

## Reproduce

```bash
python -m unittest discover -s tests/snapkv_official -v
python scripts/bench_snapkv_official.py --lengths 32768 65536 131072 --ratios 0.25 0.5 0.75 --batch-sizes 1 --repeats 3
python scripts/eval_ruler_snapkv_official.py --context-length 32768  --per-task 50 --compression-ratio 0.5
python scripts/eval_ruler_snapkv_official.py --context-length 65536  --per-task 50 --compression-ratio 0.5
python scripts/eval_ruler_snapkv_official.py --context-length 131072 --per-task 20 --compression-ratio 0.5
```
