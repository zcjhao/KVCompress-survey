"""End-to-end throughput and KV-cache capacity in vLLM: full (BF16) cache vs FP8 cache, sweeping batch size.

    python vllm_throughput.py --kv-cache-dtype auto
    python vllm_throughput.py --kv-cache-dtype fp8
    python vllm_throughput.py --kv-cache-dtype auto --lengths 32768 --batch-sizes 1 2 --output-tokens 16   # smoke test

Run each dtype in its own process: vLLM does not release GPU memory cleanly within one process.

What it measures, per (context length L, batch size B):
- B requests of L random prompt tokens are submitted at once (offline batch, like vLLM's throughput
  benchmark). Random tokens: speed depends only on lengths. Each request has different tokens, and
  prefix caching is off, so nothing is shared between requests.
- prefill pass: the same requests with max_tokens=1. Its wall time is the time until every request
  has its first token.
- full pass: max_tokens=--output-tokens with ignore_eos, so every request generates exactly that many tokens.
- From these: output tokens/s, total (prompt + output) tokens/s, requests/s, approximate decode
  tokens/s = B*(out-1) / (full - prefill), and GPU energy per output token (NVML, whole device).

Memory: vLLM preallocates the KV cache once (--gpu-memory-utilization of the GPU), so peak memory is
the same for both dtypes. What FP8 changes is how many tokens fit in that pool. The script records
the pool's capacity in tokens and the maximum number of L-token requests that can run at once. When
B exceeds that, vLLM queues the rest, and throughput stops growing with B. That plateau is where FP8
should help.

Results are appended to results/vllm_throughput_<model>_kv-<dtype>/trials.jsonl as each point
finishes, so a preempted run resumes; summary.json is rewritten after every point.
"""

import argparse
import json
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

from common import DEFAULT_MODEL, REPO_ROOT, GpuEnergy, env_info, kv_bytes_per_token


def physical_gpu() -> int:
    """NVML index of the GPU this process uses. NVML ignores CUDA_VISIBLE_DEVICES, so without this a job
    pinned to GPU 1 would read GPU 0's energy. run_vllm_2gpu.sh sets CUDA_DEVICE_ORDER=PCI_BUS_ID so
    CUDA and NVML number the GPUs the same way."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return int(first) if first.isdigit() else 0

MAX_POSITIONS = 131072  # Llama-3.1's max_position_embeddings; vLLM refuses longer sequences

DEFAULT_BATCHES = {32768: [1, 2, 4, 8, 16, 32], 65536: [1, 2, 4, 8, 16], 131072: [1, 2, 4, 8]}


def kv_capacity_tokens(llm):
    """Tokens that fit in vLLM's KV pool. The attribute path moved between vLLM versions; also printed
    in the engine log as 'GPU KV cache size: N tokens'."""
    candidates = [
        lambda: llm.llm_engine.vllm_config.cache_config,
        lambda: llm.llm_engine.cache_config,
        lambda: llm.llm_engine.engine_core.vllm_config.cache_config,
    ]
    for get in candidates:
        try:
            cc = get()
            if cc.num_gpu_blocks:
                return int(cc.num_gpu_blocks) * int(cc.block_size), int(cc.num_gpu_blocks), int(cc.block_size)
        except Exception:
            continue
    return None, None, None


def gpu_used_gb():
    try:
        out = subprocess.check_output(["nvidia-smi", "-i", str(physical_gpu()), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return round(int(out.splitlines()[0]) / 1024, 2)
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "fp8"])
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 131072])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=None,
                   help="same list for every length; default is per length (see DEFAULT_BATCHES)")
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=1, help="full passes per point (median is reported)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    from transformers import AutoConfig
    from vllm import LLM, SamplingParams, __version__ as vllm_version

    model_tag = args.model.split("/")[-1]
    out_dir = Path(args.out) / f"vllm_throughput_{model_tag}_kv-{args.kv_cache_dtype}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "trials.jsonl"
    trials = [json.loads(l) for l in trials_path.read_text().splitlines() if l.strip()] if trials_path.exists() else []
    done = {(t["length"], t["batch_size"]) for t in trials}

    # A "128K" request is 131072 tokens in total (prompt + output), the model's limit.
    max_model_len = min(max(args.lengths) + args.output_tokens, MAX_POSITIONS)
    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=False,
        seed=args.seed,
    )
    t_load = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load
    config = AutoConfig.from_pretrained(args.model)
    vocab = config.vocab_size
    capacity, num_blocks, block_size = kv_capacity_tokens(llm)
    used_gb = gpu_used_gb()
    print(f"KV pool: {capacity} tokens ({num_blocks} blocks x {block_size}); GPU memory in use: {used_gb} GB")
    energy = GpuEnergy(physical_gpu())
    rng = random.Random(args.seed)

    def prompts(batch: int, length: int):
        # Avoid the first and last ids (special tokens live at the top of Llama-3's vocabulary).
        return [{"prompt_token_ids": [rng.randrange(1000, vocab - 1000) for _ in range(length)]} for _ in range(batch)]

    def timed(batch, length, max_tokens):
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, seed=args.seed)
        reqs = prompts(batch, length)
        e0 = energy.read()
        t0 = time.perf_counter()
        outs = llm.generate(reqs, sp, use_tqdm=False)
        wall = time.perf_counter() - t0
        e1 = energy.read()
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        return wall, n_out, None if e0 is None else e1 - e0

    timed(1, 1024, 8)  # warm-up

    for length in args.lengths:
        prompt_len = min(length, MAX_POSITIONS - args.output_tokens)
        seq_tokens = prompt_len + args.output_tokens
        max_concurrency = None if capacity is None else capacity / seq_tokens
        for batch in args.batch_sizes or DEFAULT_BATCHES.get(length, [1, 2, 4, 8]):
            if (length, batch) in done:
                continue
            prefill_s, _, prefill_j = timed(batch, prompt_len, 1)
            fulls = [timed(batch, prompt_len, args.output_tokens) for _ in range(args.repeats)]
            full_s = statistics.median(w for w, _, _ in fulls)
            n_out = fulls[0][1]
            full_j = None if fulls[0][2] is None else statistics.median(j for _, _, j in fulls)
            decode_s = full_s - prefill_s
            row = {
                "length": length,
                "prompt_tokens": prompt_len,
                "output_tokens": args.output_tokens,
                "batch_size": batch,
                "fits_at_once": None if max_concurrency is None else batch <= max_concurrency,
                "prefill_s": round(prefill_s, 3),
                "full_s": round(full_s, 3),
                "full_s_trials": [round(w, 3) for w, _, _ in fulls],
                "output_tok_per_s": round(n_out / full_s, 1),
                "total_tok_per_s": round(batch * seq_tokens / full_s, 1),
                "requests_per_s": round(batch / full_s, 4),
                "decode_tok_per_s": round(batch * (args.output_tokens - 1) / decode_s, 1) if decode_s > 0 else None,
                "energy_j": None if full_j is None else round(full_j, 1),
                "energy_j_per_output_token": None if full_j is None else round(full_j / n_out, 2),
                "prefill_energy_j": None if prefill_j is None else round(prefill_j, 1),
            }
            with trials_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
            trials.append(row)
            print(f"L={length:6d} B={batch:3d}  full {full_s:7.1f} s  prefill {prefill_s:7.1f} s  "
                  f"{row['output_tok_per_s']:8.1f} out tok/s  {row['total_tok_per_s']:9.1f} total tok/s  "
                  f"fits at once: {row['fits_at_once']}")

            summary = {
                "config": vars(args),
                "engine": {"vllm": vllm_version, **{k: v for k, v in llm_kwargs.items() if k != "model"}},
                "engine_load_s": round(load_s, 1),
                "kv_cache_dtype": args.kv_cache_dtype,
                "kv_bytes_per_token": kv_bytes_per_token(config, 1 if args.kv_cache_dtype == "fp8" else 2),
                "kv_pool_tokens": capacity,
                "kv_pool_blocks": num_blocks,
                "kv_block_size": block_size,
                "kv_pool_gb": None if capacity is None else round(
                    capacity * kv_bytes_per_token(config, 1 if args.kv_cache_dtype == "fp8" else 2) / 1e9, 2),
                "max_concurrent_requests": {
                    str(L): None if capacity is None else round(capacity / (min(L, MAX_POSITIONS - args.output_tokens)
                                                                             + args.output_tokens), 2)
                    for L in args.lengths
                },
                "gpu_memory_used_gb": used_gb,
                "results": sorted(trials, key=lambda t: (t["length"], t["batch_size"])),
                "env": {**env_info(), "vllm": vllm_version, "nvml_gpu_index": physical_gpu()},
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"-> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
