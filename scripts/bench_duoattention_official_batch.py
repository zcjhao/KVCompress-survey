"""Batch throughput of the official DuoAttention code (mit-han-lab/duo-attention @ fe93c31).

Same model load, attention pattern, static KV cache and decode step as duo-attention's
eval/efficiency/benchmark_static.py (upstream left unmodified); the only change is a batch
dimension: the cache is built for --batch-sizes B and the prompt is repeated B times.
Prefill runs once per config (chunked; the chunk shrinks with B so activation memory stays flat).
Decode: --warmup then --steps single-token steps, CUDA-event timed, cache rolled back each step
(evict_last), exactly as benchmark_static.py does.

Run from ~/duo-attention with the `duo` env:
  python ~/KVCompress-survey/scripts/bench_duoattention_official_batch.py --sparsity 0.5 --out raw/sp0.5.jsonl
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.getcwd())
from duo_attn.utils import get_model, get_tokenizer, to_device, load_attn_pattern, seed_everything, sparsify_attention_heads
from duo_attn.patch.llama import enable_llama_duo_attention_static_kv_cache_eval, DuoAttentionStaticKVCache

p = argparse.ArgumentParser()
p.add_argument("--model_name", default="models/Llama-3.1-8B-Instruct")
p.add_argument("--attn_load_dir", default="attn_patterns/Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10")
p.add_argument("--sparsity", type=float, required=True)
p.add_argument("--lengths", type=int, nargs="+", default=[32768, 65536, 131072])
p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
p.add_argument("--chunk", type=int, default=32000)
p.add_argument("--warmup", type=int, default=16)
p.add_argument("--steps", type=int, default=64)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", required=True)
a = p.parse_args()

seed_everything(a.seed)
tok = get_tokenizer(a.model_name)
with torch.no_grad():
    model = get_model(a.model_name)
model.eval()
model = to_device(model, "cuda")
heads, sink, recent = load_attn_pattern(a.attn_load_dir)
heads, true_sparsity = sparsify_attention_heads(heads, None, a.sparsity)
enable_llama_duo_attention_static_kv_cache_eval(model, heads)
weights_mb = torch.cuda.memory_allocated() / 2**20
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)


@torch.no_grad()
def run(L, B):
    ids = tok("a\n\n" * L, return_tensors="pt").input_ids[:, : L - 1].cuda().repeat(B, 1)
    chunk = max(4000, a.chunk // B)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    kv = DuoAttentionStaticKVCache(model, heads, B, ids.size(1) + 5, sink, recent)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i in range(0, ids.size(1), chunk):
        out = model(input_ids=ids[:, i : i + chunk], past_key_values=kv, use_cache=True)
    torch.cuda.synchronize(); prefill_ms = (time.perf_counter() - t0) * 1000
    nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
    del out

    def step():
        model(input_ids=nxt, past_key_values=kv, use_cache=True)
        kv.evict_last(1)

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(a.steps):
        step()
    e.record(); torch.cuda.synchronize()
    ms = s.elapsed_time(e) / a.steps
    r = dict(method="duoattention-official", sparsity=a.sparsity, true_sparsity=float(true_sparsity), batch_size=B,
             prompt_len=ids.size(1), prefill_chunk=chunk, prefill_ms=prefill_ms, decode_ms_per_step=ms,
             decode_tokens_per_s=B * 1000 / ms, peak_mem_MB=torch.cuda.max_memory_allocated() / 2**20,
             kv_cache_MB=kv.memory_usage / 2**20, weights_MB=weights_mb, warmup=a.warmup, steps=a.steps)
    del kv
    return r


for L in a.lengths:
    for B in a.batch_sizes:
        try:
            r = run(L, B)
        except torch.cuda.OutOfMemoryError as ex:
            r = dict(method="duoattention-official", sparsity=a.sparsity, batch_size=B, prompt_len=L - 1, oom=True, detail=str(ex)[:200])
        torch.cuda.empty_cache()
        print(json.dumps(r), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        if r.get("oom"):
            break  # larger batches at this length will not fit either
