# Speed and memory: official DuoAttention and official KIVI

Speed and memory of the two methods, measured with their **official** code rather than our ports. These
numbers back the speed claims in the talk; the accuracy numbers stay in `duoattention-method-report.md`
and `kv-quant-method-report.md`.

## What we ran

- **DuoAttention.** [mit-han-lab/duo-attention@fe93c31](https://github.com/mit-han-lab/duo-attention/tree/fe93c314ae87306ef6629dc16713250b4718ffe7),
  `eval/efficiency/benchmark_static.py` called exactly as the repo's `scripts/efficiency.sh` calls it
  (`--seed 42 --prefilling_chunk_size 32000`). Head pattern `lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10`
  (the same pattern as `assets/duoattention_pattern/`, sink 128 + recent 256).
  Sparsity 0 is the full-cache control: every head is full, with the same static cache and code path.
  Sparsity 0.5 makes half of the KV heads streaming heads. Prompt: the script's dummy `"a\n\n" * L`.
  Prefill time is the mean of 10 runs after 3 warm-ups; decode is the mean of 100 steps after 50 warm-ups.
- **KIVI.** [jy-yuan/KIVI@876b4d2](https://github.com/jy-yuan/KIVI/tree/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6),
  `LlamaForCausalLM_KIVI` (GQA version) with Transformers 4.43.1, as KIVI pins. Group size 32,
  residual 128 (upstream defaults), KIVI-4 = 4-bit K and V, KIVI-2 = 2-bit. The baseline ("FP16") is the stock
  `LlamaForCausalLM` with `flash_attention_2` and the default dynamic cache. `scripts/bench_kivi_official.py`
  is adapted from KIVI's `mem_spd_test.py` (same dummy `"t,t,…"` prompt): one prefill pass after a 2K-token
  warm-up, then the mean of 128 greedy decode steps after 16 warm-ups. `lm_head` is applied to the last
  prompt position only, for every configuration.
- **Setup.** 1× A100-SXM4-80GB (GCP Spot, us-east5-a), Llama-3.1-8B-Instruct FP16, PyTorch 2.4.1+cu124.
  The two methods each run in their own environment (`requirements-duoattention-official.lock.txt`,
  `requirements-kivi-official.lock.txt`).

Units: GB = 10⁹ bytes, TTFT = prefill time in seconds, TPOT = decode time per token in ms (all batch 1 unless stated).

## DuoAttention: speed and memory (batch 1)

| Length | Mode | TTFT (s) | TPOT (ms) | KV cache (GB) | Peak memory (GB) |
|---|---|---:|---:|---:|---:|
| 32K  | full     | 3.34  | 30.6 | 4.30  | 24.2 |
| 32K  | DuoAttention 50% | 3.33  | 36.2 | 2.17  | 22.0 |
| 64K  | full     | 9.33  | 30.3 | 8.59  | 28.5 |
| 64K  | DuoAttention 50% | 8.05  | 35.3 | 4.32  | 24.2 |
| 128K | full     | 29.68 | 30.4 | 17.18 | 37.1 |
| 128K | DuoAttention 50% | 21.64 | 35.0 | 8.62  | 28.5 |

| Length | Prefill speedup | Decode speedup | KV cache | Peak memory |
|---|---:|---:|---:|---:|
| 32K  | 1.01× | 0.84× | 0.51× | −8.8% |
| 64K  | 1.16× | 0.86× | 0.50× | −15.0% |
| 128K | 1.37× | 0.87× | 0.50× | −23.1% |

- The KV cache is halved at every length.
- Prefill gains grow with length, because streaming heads attend over only 384 tokens and attention's share of prefill grows with length.
- Decode is about 15% slower. Full-cache TPOT is flat at about 30 ms from 32K to 128K, so decode in this
  harness is bound by fixed per-step costs (Python and kernel launches over 32 layers, plus reading
  16 GB of weights), not by reading the cache. DuoAttention's extra per-layer work (two caches, two
  attention calls) costs more than the cache reads it saves at these lengths.
- The 32K and 64K runs overlapped the KIVI install on the VM's CPUs, so they were rerun on an idle machine
  (`rerun_idle_cpu/`). TPOT and TTFT match within 1% (e.g. 32K: 30.2 vs 36.1 ms).

## KIVI: speed and memory (batch 1)

| Length | Mode | TTFT (s) | TPOT (ms) | KV cache (GB) | Peak memory (GB) |
|---|---|---:|---:|---:|---:|
| 32K  | FP16   | 3.59  | 39.4  | 4.31  | 24.7 |
| 32K  | KIVI-4 | 4.00  | 83.3  | 1.35  | 21.3 |
| 32K  | KIVI-2 | 3.81  | 81.6  | 0.82  | 20.8 |
| 64K  | FP16   | 9.77  | 47.6  | 8.61  | 33.3 |
| 64K  | KIVI-4 | 10.21 | 82.5  | 2.70  | 26.5 |
| 64K  | KIVI-2 | 10.08 | 81.2  | 1.62  | 25.5 |
| 128K | FP16   | 30.87 | 80.2  | 17.20 | 50.5 |
| 128K | KIVI-4 | 31.48 | 98.5  | 5.38  | 37.0 |
| 128K | KIVI-2 | 31.38 | 115.5 | 3.23  | 34.9 |

| Length | Decode speedup KIVI-4 / KIVI-2 | KV cache KIVI-4 / KIVI-2 | Peak memory KIVI-4 / KIVI-2 |
|---|---:|---:|---:|
| 32K  | 0.47× / 0.48× | 0.31× / 0.19× | −13.7% / −15.9% |
| 64K  | 0.58× / 0.59× | 0.31× / 0.19× | −20.2% / −23.5% |
| 128K | 0.81× / 0.69× | 0.31× / 0.19× | −26.7% / −30.9% |

KV cache sizes include KIVI's scales, minimums and fp16 residual window, so the 4-bit cache is 3.2× smaller
and the 2-bit cache 5.3× smaller (not 4× and 8×). KIVI's decode costs about 80 ms per step at any length
(dequantization kernels plus Python handling of the 8-tensor cache per layer), about 2× FP16 at 32K. The gap
narrows as FP16's dynamic cache gets slower with length. Prefill is unchanged or slightly slower (+2–11%).

### Batch sweep at 32K

| Batch | FP16 tokens/s | FP16 peak (GB) | KIVI-2 tokens/s | KIVI-2 peak (GB) |
|---:|---:|---:|---:|---:|
| 1 | 25.2 | 24.7 | 11.5 | 20.8 |
| 2 | 41.2 | 33.3 | 22.5 | 25.5 |
| 4 | 49.3 | 50.5 | 46.4 | 34.9 |
| 8 | out of memory | — | 76.0 | 53.7 |

At batch 8, FP16 runs out of memory in prefill. KIVI-2 fits batch 8 and reaches 76 tokens/s, 1.54× the best
FP16 throughput (batch 4). Its memory saving pays off as batch size, not as per-token latency.

## The two methods side by side (128K, batch 1)

The harnesses differ (DuoAttention: static cache, 32K-chunked prefill; KIVI: dynamic cache, one prefill pass),
so compare each method with **its own** full-cache baseline rather than milliseconds across methods:

| Method | Prefill speedup | Decode speedup | KV cache | Peak memory |
|---|---:|---:|---:|---:|
| DuoAttention 50% | 1.37× | 0.87× | 0.50× | −23% |
| KIVI-4 | 0.98× | 0.81× | 0.31× | −27% |
| KIVI-2 | 0.98× | 0.69× | 0.19× | −31% |

No configuration ran out of memory at 128K.

## Deviations from the official instructions

All build-only; no upstream source file was changed.

1. Under Miniforge, the README's `conda install nvidia/label/cuda-12.4.0::cuda-toolkit` resolved compiler parts
   from conda-forge at CUDA 13.5. Block-Sparse-Attention and KIVI's `quant/` kernels were built with the VM
   image's CUDA 12.9 `nvcc` and system `g++-12`, for sm_80 only. PyTorch is the cu124 wheel.
2. flash-attn 2.6.3 was installed from the official prebuilt wheel instead of compiled.
3. `setuptools<70` is pinned because `tensor_parallel==2.0.0` imports `pkg_resources`.
4. KIVI: `config._flash_attn_2_enabled = True` (an upstream switch). Without it, `LlamaModel_KIVI` builds a
   dense N×N causal mask (32 GB at 128K) that the flash prefill never reads; the decode mask is all zeros either way.

## Compute

One Spot a2-ultragpu-1g VM for 1.30 GPU-hours (2026-12-15, 21:01–22:19 UTC), setup included, about $2–4.
The VM, disk and Cloud NAT were deleted afterwards.

## Results files

- `methods/duoattention_official/latency_Llama-3.1-8B-Instruct_duoattention-official/summary.json`
  (raw `benchmark_result.txt` and stdout in `raw/`, idle-CPU rerun in `rerun_idle_cpu/`)
- `methods/kivi_official/latency_Llama-3.1-8B-Instruct_kivi-official/summary.json` (raw jsonl and logs in `raw/`)
- `methods/kivi_official/throughput_Llama-3.1-8B-Instruct_kivi-official/summary.json` (batch sweep; raw in `raw/`)
- `methods/*_official/env.txt`: commits, GPU, driver, host

## Reproduce

On a GCP Deep Learning VM (`common-cu129-ubuntu-2204-nvidia-580`, A100-80GB):

```bash
bash setup_duoattention_official.sh      # then huggingface-cli login and download the model (see the script's last lines)
bash scripts/run_duoattention_official.sh
bash setup_kivi_official.sh
bash scripts/run_kivi_official.sh        # from the repo root
```
