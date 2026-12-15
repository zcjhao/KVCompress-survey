# DuoAttention: official implementation, efficiency benchmark (A100-80GB)

Speed and memory of the **official** DuoAttention code
([mit-han-lab/duo-attention](https://github.com/mit-han-lab/duo-attention) @ `fe93c31`)
on Llama-3.1-8B-Instruct, one A100-SXM4-80GB, batch 1.

Each run is `eval/efficiency/benchmark_static.py`, invoked exactly as the repo's
`scripts/efficiency.sh` invokes it (`--seed 42 --prefilling_chunk_size 32000`), with
attention pattern `attn_patterns/Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10`
(the same pattern as `assets/duoattention_pattern/`, sink 128 + recent 256).

- **sparsity 0** = full-cache control: every head is a full-attention head (same code path and static KV cache).
- **sparsity 0.5** = DuoAttention: 50% of KV heads are streaming heads that keep only sink + recent tokens.

The prompt is the script's dummy `"a\n\n" * max_length`, cut to `max_length - 1` tokens.
Prefill is timed as the mean of 10 runs after 3 warm-ups; decode as the mean of 100 single-token steps after 50 warm-ups.

## Results

| Context | Config | Decode ms/token | Prefill ms | Peak mem, prefill (MB) | Peak mem, decode (MB) | KV cache (MB) |
|---|---|---:|---:|---:|---:|---:|
| 32K  | full (sparsity 0)   | 30.56 | 3,343  | 23,050 | 19,422 | 4,096.5 |
| 32K  | DuoAttention 50%    | 36.25 | 3,326  | 21,026 | 17,399 | 2,072.3 |
| 64K  | full (sparsity 0)   | 30.26 | 9,332  | 27,147 | 23,519 | 8,192.5 |
| 64K  | DuoAttention 50%    | 35.33 | 8,049  | 23,074 | 19,448 | 4,120.3 |
| 128K | full (sparsity 0)   | 30.45 | 29,676 | 35,340 | 31,712 | 16,384.5 |
| 128K | DuoAttention 50%    | 34.97 | 21,644 | 27,171 | 23,545 | 8,216.3 |

DuoAttention 50% relative to the full-cache control (above 1.00× = DuoAttention faster):

| Context | Decode speedup | Prefill speedup | Peak prefill memory | KV cache size |
|---|---:|---:|---:|---:|
| 32K  | 0.84× | 1.01× | −8.8%  | 0.51× |
| 64K  | 0.86× | 1.16× | −15.0% | 0.50× |
| 128K | 0.87× | 1.37× | −23.1% | 0.50× |

No run ran out of memory; 128K fits comfortably (peak 35 GB full, 27 GB DuoAttention).

## Reading the numbers

- **Memory is the clear win.** The KV cache is halved at every length, and peak memory drops by 2 GB at 32K and by 8 GB at 128K.
- **Prefill gets faster as context grows**: 1.37× at 128K. Streaming heads attend over only 384 tokens, and the attention share of prefill grows with length. At 32K, where attention is a small share of the work, there is no gain.
- **Decode is *slower* at batch 1 in this harness (≈0.85×).** Full-cache decode stays flat at about 30 ms/token from 32K to 128K. That means decode here is bound by fixed per-step costs (Python/kernel-launch overhead across 32 layers, plus reading 16 GB of weights), not by reading the KV cache. DuoAttention's decode step does extra work per layer (separate full/streaming caches and two attention calls), and that overhead outweighs the KV reads it saves at these lengths. The paper's decode gains come from settings where KV reads dominate (longer contexts, larger batches, or multi-head models with bigger caches).
- 32K/64K were first measured while the KIVI environment was compiling on the same VM's CPUs. They were rerun on an idle machine; see below.

## Rerun on idle CPU (`rerun_idle_cpu/`)

The rerun is identical to the main table within about 1%, so the CPU contention did not affect the numbers:

| Context | Config | Decode ms/token | Prefill ms | Peak mem, prefill (MB) | KV cache (MB) |
|---|---|---:|---:|---:|---:|
| 32K | full | 30.16 | 3,345 | 23,050 | 4,096.5 |
| 32K | DuoAttention 50% | 36.07 | 3,329 | 21,026 | 2,072.3 |
| 64K | full | 30.05 | 9,381 | 27,147 | 8,192.5 |
| 64K | DuoAttention 50% | 35.48 | 8,115 | 23,074 | 4,120.3 |

## Cost

The VM ran 1.30 h (21:01–22:19 UTC, 2026-12-15) for setup, all DuoAttention runs and all KIVI runs (`../kivi_official`).
On the Spot a2-ultragpu-1g that is roughly $2–4 in total. The VM, its disk and the Cloud NAT/router were deleted afterwards.

## Environment and deviations

See `env.txt` for versions, commits, GPU and pip freeze. The VM install and run scripts are in `vm_scripts/`.

Deviations from the README's "Training and Evaluation Environment", all build-only:
1. `conda install nvidia/label/cuda-12.4.0::cuda-toolkit` under Miniforge resolved compiler parts from conda-forge at CUDA 13.5. So Block-Sparse-Attention was built with the VM image's CUDA 12.9 `nvcc` and system `g++-12` instead. PyTorch is the cu124 wheel (2.4.1+cu124).
2. Block-Sparse-Attention was compiled for sm_80 only (`BLOCK_SPARSE_ATTN_CUDA_ARCHS=80`) to shorten the build.
3. flash-attn 2.6.3 was installed from the official prebuilt wheel (`cu123torch2.4cxx11abiFALSE-cp310`) rather than compiled.
4. `setuptools<70` was pinned because `tensor_parallel==2.0.0` imports `pkg_resources`, which recent setuptools removed. The first attempt failed on import before measuring anything.

No DuoAttention source file was modified.
