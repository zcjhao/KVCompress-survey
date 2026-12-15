# KIVI: official implementation, efficiency benchmark (A100-80GB)

Speed and memory of the **official** KIVI code
([jy-yuan/KIVI](https://github.com/jy-yuan/KIVI) @ `876b4d2`, `LlamaForCausalLM_KIVI` from `models/llama_kivi.py`, which supports GQA)
on Llama-3.1-8B-Instruct in fp16, on the same A100-SXM4-80GB VM as `../duoattention_official`.

KIVI settings: group_size 32, residual_length 128 (fp16 recent window), `use_flash=True`; KIVI-4 = 4-bit K and V, KIVI-2 = 2-bit K and V.
Baseline "FP16" = stock `transformers.LlamaForCausalLM` (transformers 4.43.1, as KIVI pins) with `attn_implementation="flash_attention_2"` and the default dynamic KV cache.

## Benchmark

`vm_scripts/kivi_bench.py` is adapted from KIVI's `mem_spd_test.py`; upstream files were not modified. It uses the same dummy `"t,t,…"` prompt, cut to exactly N tokens. For each length:
- **Prefill**: one forward pass over the full prompt (timed once, after a 2K-token warm-up run). `lm_head` is applied only to the last position, so a [N × 128K vocab] logits tensor doesn't dominate memory. This is the same for every config.
- **Decode**: 16 warm-up steps, then the mean of 128 single-token greedy steps (CUDA-synchronized per step).
- **Peak memory**: `torch.cuda.max_memory_allocated()` over prefill + decode. **KV cache**: bytes of all cache tensors after decoding (for KIVI this includes the quantized codes, scales, minimums and the fp16 residual window).

One upstream config switch is set: `config._flash_attn_2_enabled = True`. Without it, `LlamaModel_KIVI` builds a dense [N × N] 4-D causal mask (32 GB at 128K) that the flash prefill path never reads; the decode mask is all zeros either way. Results are therefore identical, without an O(N²) artifact.

## Batch 1, varying context (`batch1_lengths/`)

| Context | Config | Decode ms/token | Prefill ms | Peak memory (MB) | KV cache (MB) | KV vs FP16 |
|---|---|---:|---:|---:|---:|---:|
| 32K  | FP16    | 39.37  | 3,593  | 23,553 | 4,114  | 1.00× |
| 32K  | KIVI-4  | 83.34  | 4,001  | 20,325 | 1,292  | 0.31× |
| 32K  | KIVI-2  | 81.64  | 3,808  | 19,813 | 779    | 0.19× |
| 64K  | FP16    | 47.55  | 9,771  | 31,746 | 8,210  | 1.00× |
| 64K  | KIVI-4  | 82.55  | 10,208 | 25,318 | 2,572  | 0.31× |
| 64K  | KIVI-2  | 81.22  | 10,084 | 24,293 | 1,547  | 0.19× |
| 128K | FP16    | 80.17  | 30,870 | 48,130 | 16,402 | 1.00× |
| 128K | KIVI-4  | 98.49  | 31,476 | 35,303 | 5,132  | 0.31× |
| 128K | KIVI-2  | 115.46 | 31,385 | 33,255 | 3,083  | 0.19× |

KIVI relative to FP16 (above 1.00× = KIVI faster):

| Context | Decode speedup KIVI-4 | Decode speedup KIVI-2 | Peak memory KIVI-4 | Peak memory KIVI-2 |
|---|---:|---:|---:|---:|
| 32K  | 0.47× | 0.48× | −13.7% | −15.9% |
| 64K  | 0.58× | 0.59× | −20.2% | −23.5% |
| 128K | 0.81× | 0.69× | −26.7% | −30.9% |

No configuration ran out of memory at 128K.

## Batch sweep at 32K (`batch_sweep_32k/`)

| Batch | FP16 tokens/s | FP16 peak (MB) | KIVI-2 tokens/s | KIVI-2 peak (MB) |
|---:|---:|---:|---:|---:|
| 1 | 25.2 | 23,537 | 11.5 | 19,813 |
| 2 | 41.2 | 31,750 | 22.5 | 24,301 |
| 4 | 49.3 | 48,175 | 46.4 | 33,276 |
| 8 | **OOM** | — | **76.0** | 51,223 |

(Decode throughput = batch × 1000 / decode ms per step; 64 timed steps. The batch-1 rows repeat the main table's 32K rows within 10%.)

## Reading the numbers

- **KIVI is a memory method, not a batch-1 latency method.** It shrinks the KV cache 3.2× (4-bit) and 5.3× (2-bit), including scales, minimums and the residual window. But its decode step is about 80 ms regardless of length, about 2× slower than FP16 at 32K. The fixed cost is its dequantize/matmul kernels plus Python-level handling of the 8-tensor cache per layer.
- **The gap closes as context grows**, because FP16 decode grows with length (the dynamic cache re-reads and re-concatenates 16 GB of KV per step at 128K): 0.47× at 32K → 0.81× at 128K for KIVI-4.
- **The payoff is batch size**: at 32K, FP16 runs out of memory at batch 8, while KIVI-2 fits batch 8 in 51 GB and reaches 76 tokens/s, 1.54× the best FP16 throughput (49.3 tokens/s at batch 4).
- Prefill is unchanged or slightly slower (+1–11%): KIVI prefill is the same flash attention plus a quantization pass over the cache.

## Comparing with DuoAttention

DuoAttention (`../duoattention_official`) uses its own harness (static pre-allocated cache, chunked prefill, decode around 30 ms flat). Its millisecond numbers are not directly comparable with the HF-generate-style harness here. Compare each method against **its own** full-cache baseline:

| at 128K, batch 1 | Decode vs own baseline | Prefill vs own baseline | KV cache vs own baseline |
|---|---:|---:|---:|
| DuoAttention 50% | 0.87× | 1.37× | 0.50× |
| KIVI-4 | 0.81× | 0.98× | 0.31× |
| KIVI-2 | 0.69× | 0.98× | 0.19× |

## Files and deviations

- `env.txt`: KIVI commit, pip freeze. GPU/VM details and GPU-hours are in `../duoattention_official/env.txt` (shared VM).
- `vm_scripts/`: the install script (`kivi_setup.sh`), the benchmark (`kivi_bench.py`) and the runner.
- `failed_attempt1/`: the first attempt, which stopped before measuring. The prompt builder assumed 1 token per `"t,"`, but the Llama-3 tokenizer merges them (about 2 characters per token). Fixed by building a longer string and truncating to exactly N tokens.
- The KIVI CUDA extension (`quant/`) was built with the VM image's CUDA 12.9 `nvcc` and `g++-12` for sm_80, against torch 2.4.1+cu124 (the version KIVI's pyproject pins). flash-attn 2.6.3 came from the official prebuilt wheel.
