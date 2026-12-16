"""Speed and memory of the official SnapKV code (scripts/snapkv_official) vs. a full-cache control.

Both modes run through the same patched attention, the same model load and the same random prompt,
so the only difference is whether the prefill writes a compressed cache. This replaces the kvpress
latency numbers, which the reviewer ruled out for speed.

    python scripts/bench_snapkv_official.py --lengths 32768 65536 131072 --ratios 0.25 0.5 0.75 --batch-sizes 1

Reports per (batch size, length, mode): TTFT, TPOT, decode tokens/s (all sequences), KV-cache GB
after prefill, and peak allocated GB. Medians over --repeats; modes are interleaved within each repeat.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from common import DEFAULT_MODEL, cache_bytes, env_info, kv_bytes_per_token, set_seed
from snapkv_official import disable_budget, enable_snapkv, set_budget
from snapkv_official.port import KERNEL_SIZE, POOLING, WINDOW_SIZE


def replicate_cache(cache, batch: int) -> None:
    """Copy a batch-1 DynamicCache `batch` times along the batch dim (in place)."""
    rep = lambda t: t.repeat(batch, *([1] * (t.dim() - 1)))
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            layer.keys, layer.values = rep(layer.keys), rep(layer.values)
    else:
        cache.key_cache = [rep(t) for t in cache.key_cache]
        cache.value_cache = [rep(t) for t in cache.value_cache]


@torch.inference_mode()
def run_once(model, ratio, batch: int, length: int, decode_tokens: int, vocab: int, replicate: bool = False) -> dict:
    """ratio None = full-cache control."""
    if ratio is None:
        disable_budget(model)
        kept = length
    else:
        kept = set_budget(model, length, ratio)
    # replicate: prefill one sequence and copy its (compressed) cache, so the batch is limited by cache
    # memory, not by one-pass prefill activations; ttft_s is then the single-sequence prefill.
    input_ids = torch.randint(0, vocab, (1 if replicate else batch, length), device=model.device)
    cache = DynamicCache()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, past_key_values=cache, logits_to_keep=1)
    next_tok = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0
    del out
    if replicate and batch > 1:
        torch.cuda.empty_cache()
        replicate_cache(cache, batch)
        next_tok = next_tok.repeat(batch, 1)
    kv = cache_bytes(cache)

    # Explicit positions: after eviction the cache is shorter than the sequence.
    t0 = time.perf_counter()
    for i in range(decode_tokens):
        pos = torch.full((batch, 1), length + i, device=model.device)
        out = model(input_ids=next_tok, past_key_values=cache, position_ids=pos, logits_to_keep=1)
        next_tok = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t0
    return {
        "kept_tokens": kept,
        "ttft_s": ttft,
        "tpot_ms": decode_s / decode_tokens * 1e3,
        "decode_tokens_per_s": batch * decode_tokens / decode_s,
        "kv_cache_gb": kv / 1e9,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 131072])
    p.add_argument("--ratios", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results"))
    p.add_argument("--replicate-prefill", action="store_true",
                   help="decode-capacity variant: prefill one sequence and copy its cache to the batch")
    args = p.parse_args()

    set_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
    ).eval()
    enable_snapkv(model)
    vocab = model.config.vocab_size
    weights_gb = torch.cuda.memory_allocated() / 1e9
    run_once(model, 0.5, 1, 512, 8, vocab)  # warm-up

    modes = [None] + args.ratios
    rows = []
    oom_before = set()
    for batch in args.batch_sizes:
        for length in args.lengths:
            trials = {m: [] for m in modes}
            oom = set()
            for _ in range(args.repeats):
                for m in modes:
                    if m in oom:
                        continue
                    if (length, m) in oom_before:  # a smaller batch already ran out of memory
                        oom.add(m)
                        continue
                    try:
                        trials[m].append(run_once(model, m, batch, length, args.decode_tokens, vocab, args.replicate_prefill))
                    except torch.cuda.OutOfMemoryError:
                        oom.add(m)
                        torch.cuda.empty_cache()
            oom_before.update((length, m) for m in oom)
            for m in modes:
                row = {"batch_size": batch, "length": length, "mode": "full" if m is None else "snapkv",
                       "compression_ratio": 0.0 if m is None else m}
                if m in oom or not trials[m]:
                    row["oom"] = True
                else:
                    row.update({k: statistics.median(t[k] for t in trials[m]) for k in trials[m][0]})
                    print(f"bs={batch} len={length:6d} {row['mode']:6s} r={row['compression_ratio']:.2f}  "
                          f"TTFT {row['ttft_s']:.2f} s  TPOT {row['tpot_ms']:.1f} ms  "
                          f"KV {row['kv_cache_gb']:.2f} GB  peak {row['peak_memory_gb']:.2f} GB", flush=True)
                rows.append(row)

    model_tag = args.model.split("/")[-1]
    out_dir = Path(args.out) / f"latency_{model_tag}_snapkv-official"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": vars(args),
        "implementation": "official SnapKV selection (FasterDecoding/SnapKV@e216ddc) ported to Transformers 5.2; "
                          "scores averaged over each GQA group so the cache keeps 8 KV heads",
        "snapkv": {"window_size": WINDOW_SIZE, "kernel_size": KERNEL_SIZE, "pooling": POOLING},
        "weights_gb": round(weights_gb, 2),
        "kv_bytes_per_token_uncompressed": kv_bytes_per_token(model.config),
        "prefill_mode": "bs1_replicated" if args.replicate_prefill else "batched",
        "results": rows,
        "env": env_info(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"-> {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
