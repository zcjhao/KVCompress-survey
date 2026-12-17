# Usage: see scripts/run_kivi_official.sh. Results: methods/kivi_official/.
# Adapted from KIVI's mem_spd_test.py (upstream file left unmodified).
# Long-context benchmark: prefill time, decode ms/token, peak GPU memory, KV cache bytes.
# Prefill runs the decoder stack (model.model) and applies lm_head to the LAST position only, so the
# [seq x vocab] logits tensor (32 GB fp32 at 128K) does not dominate memory; same for all configs.
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.environ.get("KIVI_DIR", os.path.expanduser("~/KIVI")))  # official KIVI checkout (setup_kivi_official.sh)
from transformers import LlamaConfig, AutoTokenizer, LlamaForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--model", default=os.path.expanduser("~/duo-attention/models/Llama-3.1-8B-Instruct"))
p.add_argument("--mode", choices=["fp16", "kivi4", "kivi2"], required=True)
p.add_argument("--lengths", default="32768,65536,131072")
p.add_argument("--bs", type=int, default=1)
p.add_argument("--decode_warmup", type=int, default=16)
p.add_argument("--decode_steps", type=int, default=128)
p.add_argument("--out", required=True)
p.add_argument("--replicate_prefill", action="store_true",
               help="decode-capacity variant: prefill ONE sequence, then copy its cache --bs times, so the batch is "
                    "limited by cache memory rather than by one-pass prefill activations (prompts are identical anyway); "
                    "prefill_ms is then the single-sequence prefill")
a = p.parse_args()

config = LlamaConfig.from_pretrained(a.model)
if a.mode == "fp16":
    model = LlamaForCausalLM.from_pretrained(a.model, config=config, torch_dtype=torch.float16,
                                             low_cpu_mem_usage=True, attn_implementation="flash_attention_2")
else:
    from models.llama_kivi import LlamaForCausalLM_KIVI
    bits = 4 if a.mode == "kivi4" else 2
    config.k_bits = bits; config.v_bits = bits
    config.group_size = 32; config.residual_length = 128
    config.use_flash = True
    # Upstream switch: skip building a 4-D [n x n] causal mask (flash prefill ignores it; decode mask is all-zero).
    config._flash_attn_2_enabled = True
    model = LlamaForCausalLM_KIVI.from_pretrained(a.model, config=config, torch_dtype=torch.float16,
                                                  low_cpu_mem_usage=True)
model.cuda().eval()
tok = AutoTokenizer.from_pretrained(a.model)

def kv_bytes(pkv):
    if hasattr(pkv, "key_cache"):
        return sum(t.numel() * t.element_size() for t in pkv.key_cache + pkv.value_cache)
    n = 0
    for layer in pkv:
        for t in layer:
            if torch.is_tensor(t): n += t.numel() * t.element_size()
    return n

def replicate(pkv, B):
    """Copy a batch-1 cache B times along the batch dim (DynamicCache or KIVI's per-layer tuples)."""
    if hasattr(pkv, "key_cache"):
        pkv.key_cache = [t.repeat(B, *([1] * (t.dim() - 1))) for t in pkv.key_cache]
        pkv.value_cache = [t.repeat(B, *([1] * (t.dim() - 1))) for t in pkv.value_cache]
        return pkv
    return tuple(tuple(t.repeat(B, *([1] * (t.dim() - 1))) if torch.is_tensor(t) else t for t in layer) for layer in pkv)

def make_ids(L):
    s = "t," * (L + 64)  # dummy "t," prompt as in mem_spd_test.py (Llama-3 BPE packs ~2 chars/token)
    ids = tok(s[:-1], return_tensors="pt").input_ids[:, :L]
    assert ids.shape[1] == L, ids.shape
    return ids.repeat(a.bs, 1).cuda()

@torch.no_grad()
def run(L, steps, warm):
    ids = make_ids(L)
    if a.replicate_prefill:
        ids = ids[:1]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.model(input_ids=ids, use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:, -1:, :])
    torch.cuda.synchronize(); prefill_ms = (time.perf_counter() - t0) * 1000
    prefill_peak = torch.cuda.max_memory_allocated()
    pkv = out.past_key_values
    nxt = logits.argmax(-1)
    del out, logits
    if a.replicate_prefill and a.bs > 1:
        torch.cuda.empty_cache()
        pkv = replicate(pkv, a.bs)
        nxt = nxt.repeat(a.bs, 1)
    times = []
    for i in range(warm + steps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        o = model.model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        lg = model.lm_head(o.last_hidden_state[:, -1:, :]); nxt = lg.argmax(-1); pkv = o.past_key_values
        del o
        torch.cuda.synchronize()
        if i >= warm: times.append((time.perf_counter() - t0) * 1000)
    res = dict(mode=a.mode, bs=a.bs, prompt_len=L, prefill_ms=prefill_ms,
               decode_ms_per_step=sum(times) / len(times),
               decode_ms_per_step_median=sorted(times)[len(times) // 2],
               decode_tokens_per_s=a.bs * 1000 * len(times) / sum(times),
               peak_mem_prefill_MB=prefill_peak / 2**20, peak_mem_total_MB=torch.cuda.max_memory_allocated() / 2**20,
               weights_and_base_MB=base / 2**20, kv_cache_MB_after_decode=kv_bytes(pkv) / 2**20,
               decode_warmup=warm, decode_steps=steps,
               prefill_mode="bs1_replicated" if a.replicate_prefill else "batched")
    del pkv
    return res

print("warmup...", flush=True)
run(2048, 4, 4)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for L in [int(x) for x in a.lengths.split(",")]:
    try:
        r = run(L, a.decode_steps, a.decode_warmup)
    except torch.cuda.OutOfMemoryError as e:
        r = dict(mode=a.mode, bs=a.bs, prompt_len=L, error="OOM", detail=str(e)[:300])
    torch.cuda.empty_cache()
    print(json.dumps(r), flush=True)
    with open(a.out, "a") as f: f.write(json.dumps(r) + "\n")
