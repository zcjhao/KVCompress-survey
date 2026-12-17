# KV-cache compression for long context: a survey and benchmark

**SLLM Fall 2026 final project, Theme 6. Team T06:** Jiahao Chen Zhou (jc6980), Lin Zhang (lz3145), Leah Li (ql2481).

**Repository:** https://github.com/zcjhao/KVCompress-survey

The KV cache of a long prompt can outgrow the model itself: for Llama-3.1-8B it is 128 KiB per
token, so 17 GB at 128K tokens next to 16 GB of weights. We survey the main ways to shrink it and
test one method from three of the four families on the same model, benchmark and full-cache
baseline, measuring accuracy, memory, batch-1 speed and batch throughput.

Final paper and slides: `deliverables/T06_SLLM_Final_Paper.pdf` and `deliverables/T06_SLLM_Final_Presentation.pptx`.

## Map of the field

| Family | Idea | Methods surveyed | Tested here |
|---|---|---|---|
| Token eviction | Keep only the tokens that matter | StreamingLLM, H2O, SnapKV | **SnapKV** (official code + kvpress) |
| KV quantization | Keep every token in fewer bits | FP8 KV cache, KIVI, KVQuant | **FP8**, **KIVI-4 / KIVI-2** (harness, official KIVI code, vLLM for FP8) |
| Head-level | Full cache only for the heads that need it | DuoAttention | **DuoAttention** (functional port + official code) |
| Sparse attention | Attend to a learned subset of blocks | NSA, Quest | Surveyed only: NSA needs a model trained with it |

## Setup

| | |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct`, BF16/FP16 |
| Benchmark | RULER, 13 tasks, at 32K / 64K / 128K tokens, greedy decoding, RULER's string-match scoring |
| Data | [`Jhc6880/ruler-long`](https://huggingface.co/datasets/Jhc6880/ruler-long), pinned commit in `scripts/common.py`; fixed example splits in `splits/` (50 per task at 32K/64K = 650 examples, 20 per task at 128K = 260), seed 0 |
| Hardware | 1× NVIDIA A100-SXM4-80GB per run (GCP Spot, and RunPod for DuoAttention and quantization) |
| Software | Pinned in `requirements*.lock.txt` (torch 2.14.1, transformers 5.2.0, kvpress 0.5.5; vLLM 0.35.0; official KIVI and DuoAttention envs pinned separately) |
| Official code | SnapKV [`FasterDecoding/SnapKV@e216ddc`](https://github.com/FasterDecoding/SnapKV/tree/e216ddc84c5bd210378cbdbbba12ba02102aa640), DuoAttention [`mit-han-lab/duo-attention@fe93c31`](https://github.com/mit-han-lab/duo-attention/tree/fe93c314ae87306ef6629dc16713250b4718ffe7), KIVI [`jy-yuan/KIVI@876b4d2`](https://github.com/jy-yuan/KIVI/tree/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6) |

Accuracy comes from the shared harness (kvpress, or each method's code wired into the same
RULER pipeline). Speed comes only from official implementations or vLLM, and each method is compared
only with its own full cache, because the harnesses differ.

## Repository map

| Path | What it holds |
|---|---|
| `scripts/eval_ruler.py`, `scripts/common.py` | Shared RULER harness: loading, scoring, KV size, timing, memory, energy |
| `scripts/presses/` | One file per method for the harness (`snapkv.py`, `fp8.py`, `kivi.py`, DuoAttention utilities) |
| `scripts/kv_quant.py` | FP8 and KIVI-4/KIVI-2 quantized caches |
| `scripts/snapkv_official/`, `scripts/eval_ruler_snapkv_official.py`, `scripts/bench_snapkv_official.py` | Official SnapKV selection code (ported to Transformers 5.2), its RULER run and speed bench |
| `native_methods/duoattention/` | DuoAttention functional port with separate retrieval and streaming caches |
| `scripts/*duoattention_official*`, `scripts/*kivi_official*`, `setup_*_official.sh` | Official DuoAttention and KIVI speed and throughput benches |
| `scripts/vllm_*.py`, `run_vllm.sh`, `setup_vllm.sh` | vLLM full-cache check, FP8 KV capacity and throughput |
| `baselines/` | Full-cache results (the reference for every comparison) |
| `methods/<method>/` | Every run's `summary.json` and per-example `predictions.jsonl`, plus logs |
| `reports/` | One report per method, with caveats, compute and per-task tables |
| `splits/`, `data/` | Fixed example lists; scripts to regenerate the dataset |
| `tests/` | CPU tests for the quantized caches, the SnapKV port and the DuoAttention port |
| `infra/` | GCP VM creation and Spot-preemption supervisor |
| `docs/harness.md` | Full harness guide: VM, environment, adding a method, step-by-step runs |

## Results

RULER accuracy (%), 32K / 64K / 128K. Full cache: **88.7 / 86.7 / 77.3**.

| Method | KV kept | Accuracy | Notes |
|---|---|---|---|
| FP8 KV cache | 50% of bytes | 89.2 / 86.3 / 76.8 | vLLM at 32K: 88.8 vs 88.4 BF16 |
| KIVI-4 | ~31% of bytes | 89.2 / 86.5 / 78.0 | |
| KIVI-2 | ~19% of bytes | 86.1 / 80.4 / 64.2 | Fails on multi-key UUID retrieval at 128K |
| SnapKV, sees the question (official) | 50% | 88.1 / 86.0 / 77.7 | |
| SnapKV, sees the question (official) | 25% | 88.3 / 84.3 / see report | |
| SnapKV, compressed before the question (kvpress) | 50% | 68.1 / 57.5 / 44.4 | |
| SnapKV, compressed before the question (kvpress) | 25% | 46.4 / 36.2 / 30.0 | |
| DuoAttention (port) | 50% of heads | 85.2 / 81.2 / 67.7 | Matched full control: 88.7 / 86.6 / 77.7 |
| DuoAttention (port) | 25% of heads | 42.6 / 35.1 / 7.9 | |

Speed, each method vs. its own full cache with official code (32K / 64K / 128K):

| Method | Batch-1 decode | Best batch throughput |
|---|---|---|
| SnapKV 50% / 25% | 0.98–1.38x | 1.9–2.0x / 3.5–3.9x |
| DuoAttention 50% / 25% | 0.84–0.87x (prefill 1.37x at 128K) | 1.8–1.9x / 3.3–3.5x |
| KIVI-4 / KIVI-2 | 0.47–0.81x / 0.48–0.69x | 1.5–1.6x / 1.8–1.9x |
| FP8 in vLLM | 1.10–1.32x decode | 0.95–1.05x end to end (prefill dominates); KV pool 447K → 880K tokens |

**Main findings**

1. Eviction works only if it sees the question: SnapKV keeping 50% matches the full cache when the
   question is in the prompt, and loses 21–33 points when the context is compressed first.
2. 4-bit quantization (FP8, KIVI-4) is free in accuracy; 2-bit breaks on exact recall at 128K.
3. Memory saved is not speed at batch 1. It pays off as a bigger batch: 1.5–3.9x throughput.

Details, per-task tables and caveats: [`baselines/README.md`](baselines/README.md) and the reports
in [`reports/`](reports/): `snapkv-official-report.md`, `kv-quant-method-report.md`,
`duoattention-method-report.md`, `official-duoattention-kivi-efficiency.md` and
`official-throughput.md`.

## How to rerun

Environment (on a machine with one A100-80GB):

```bash
git clone https://github.com/zcjhao/KVCompress-survey && cd KVCompress-survey
bash setup_env.sh --locked && source .venv/bin/activate   # exact versions from requirements.lock.txt
hf auth login                                             # accept the Llama 3.1 licence first
```

**Main result (full cache vs. SnapKV, RULER 32K):**

```bash
PRESS=none RATIO=0 bash run_method.sh          # full-cache baseline: latency + RULER 32K/64K/128K
PRESS=snapkv RATIO=0.5 bash run_method.sh      # SnapKV compressed before the question (kvpress)
python scripts/eval_ruler_snapkv_official.py --context-length 32768 --per-task 50 --compression-ratio 0.5   # SnapKV that sees the question
```

Each run writes `results/<run>/summary.json` (accuracy overall and per task) and `predictions.jsonl`;
compare with the committed folders under `baselines/` and `methods/`. 32K takes about 50 minutes
per setting; the full 32K/64K/128K run about 6 hours.

Other methods:

```bash
PRESS=fp8 RATIO=0.5 bash run_method.sh                    # FP8; PRESS=kivi RATIO=0.75 / 0.875 for KIVI-4 / KIVI-2
python -m native_methods.duoattention.runner --mode native --context-length 32768 --per-task 50 \
    --compression-ratio 0.5 --chunk-size 512 --out results   # DuoAttention (see methods/duoattention_r0.5/README.md)
bash setup_duoattention_official.sh && bash scripts/run_duoattention_official.sh   # official DuoAttention speed
bash setup_kivi_official.sh && bash scripts/run_kivi_official.sh                   # official KIVI speed
bash scripts/run_throughput_official.sh                   # batch throughput, all three official codes
bash setup_vllm.sh && bash run_vllm.sh                    # vLLM full-cache check and FP8 KV
python -m unittest discover -s tests -v                   # CPU tests
```

`docs/harness.md` covers the VM, Spot preemption and adding a new method.

## Compute

All runs used one A100-SXM4-80GB at a time. About 100 A100-hours went into the results above:
quantization 22 (incl. vLLM), DuoAttention 43, official SnapKV 7, kvpress SnapKV about 22, baseline
about 6, official DuoAttention/KIVI speed 1.3. The batch-throughput sweep and the 25% official
SnapKV run on 2026-12-16/17 add about 9 VM-hours. Per-run `compute_hours` are in each `summary.json`;
each report has its own compute section.

## Licenses

Our code is under the [MIT License](LICENSE). Third-party parts keep their own licenses:
the SnapKV selection code (`scripts/snapkv_official/LICENSE`) and the DuoAttention head pattern
(`assets/duoattention_pattern/LICENSE`). The model is under the Llama 3.1 Community License (not
redistributed here). The RULER data is generated with NVIDIA's RULER (Apache-2.0); its QA tasks use
SQuAD and HotpotQA (CC BY-SA 4.0).

## Contributions

- **Jiahao Chen Zhou:** RULER harness and dataset, full-cache baseline, SnapKV (kvpress and official
  code, question-aware vs. question-blind), official-code speed and batch-throughput benchmarks for
  SnapKV, DuoAttention and KIVI, reviews, slides.
- **Lin Zhang:** DuoAttention (functional port with separate retrieval and streaming caches, matched
  full control, RULER at 50% and 25%, memory, latency and throughput), NSA and the eight-paper survey,
  comparison with the DuoAttention paper.
- **Leah Li:** KV quantization (FP8, KIVI-4, KIVI-2 caches and tests, RULER and latency), vLLM
  full-cache check and FP8 KV capacity and throughput, compute summary.

## AI tool use

- Claude Code (Anthropic) was used to write and review benchmark scripts (harness, official-code
  benches, vLLM scripts), to run experiments on the GPU VMs, to draft report sections and slides, and
  to review pull requests.
- GPT-6.2 Astra was used to assist with the DuoAttention experiments and report organization.

All code was reviewed by the team, and every number comes from our own runs committed under
`baselines/` and `methods/`.
