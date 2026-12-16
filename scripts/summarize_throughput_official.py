"""Turn the raw output of scripts/run_throughput_official.sh into summary.json files and markdown tables.

    python scripts/summarize_throughput_official.py results/throughput_official
    python scripts/summarize_throughput_official.py results/throughput_official_replicated   # KIVI + SnapKV only

Writes methods/<method>_official/throughput_Llama-3.1-8B-Instruct_<method>-official/summary.json
(GB = 1e9 bytes; ttft_s = prefill time of the whole batch; tpot_ms = time per decode step;
decode_tokens_per_s = batch_size * 1000 / tpot_ms), copies the raw files to raw/ beside it,
and prints the tables used in reports/official-throughput.md.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MB = 2**20 / 1e9  # MiB -> GB
LABEL = {32768: "32K", 32767: "32K", 65536: "64K", 65535: "64K", 131072: "128K", 131071: "128K"}


def jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def duo(raw):
    rows = []
    for f in sorted((raw / "duoattention").glob("sp*.jsonl")):
        for r in jsonl(f):
            cfg = "full" if r["sparsity"] == 0 else f"duo-{int(round((1 - r['sparsity']) * 100))}%"
            row = dict(config=cfg, sparsity=r["sparsity"], length=LABEL[r["prompt_len"]], prompt_len=r["prompt_len"],
                       batch_size=r["batch_size"])
            if r.get("oom"):
                row["oom"] = True
            else:
                row.update(ttft_s=r["prefill_ms"] / 1e3, tpot_ms=r["decode_ms_per_step"],
                           decode_tokens_per_s=r["decode_tokens_per_s"], kv_cache_gb=r["kv_cache_MB"] * MB,
                           peak_memory_gb=r["peak_mem_MB"] * MB, prefill_chunk=r["prefill_chunk"])
            rows.append(row)
    return rows


def kivi(raw):
    rows = []
    for m in ["fp16", "kivi4", "kivi2"]:
        for r in jsonl(raw / "kivi" / f"{m}.jsonl"):
            cfg = {"fp16": "full", "kivi4": "kivi-4", "kivi2": "kivi-2"}[m]
            row = dict(config=cfg, length=LABEL[r["prompt_len"]], prompt_len=r["prompt_len"], batch_size=r["bs"])
            if r.get("error") == "OOM":
                row["oom"] = True
            else:
                row.update(ttft_s=r["prefill_ms"] / 1e3, tpot_ms=r["decode_ms_per_step"],
                           decode_tokens_per_s=r["decode_tokens_per_s"], kv_cache_gb=r["kv_cache_MB_after_decode"] * MB,
                           peak_memory_gb=r["peak_mem_total_MB"] * MB)
            rows.append(row)
    return rows


def snapkv(raw):
    rows = []
    for f in sorted((raw / "snapkv").glob("*/summary.json")):
        for r in json.loads(f.read_text())["results"]:
            cfg = "full" if r["mode"] == "full" else f"snapkv-{int(round((1 - r['compression_ratio']) * 100))}%"
            row = dict(config=cfg, compression_ratio=r["compression_ratio"], length=LABEL[r["length"]],
                       prompt_len=r["length"], batch_size=r["batch_size"])
            if r.get("oom"):
                row["oom"] = True
            else:
                row.update({k: r[k] for k in ["ttft_s", "tpot_ms", "decode_tokens_per_s", "kv_cache_gb", "peak_memory_gb", "kept_tokens"]})
            rows.append(row)
    return rows


def tables(name, rows):
    out = [f"### {name}"]
    cfgs = list(dict.fromkeys(r["config"] for r in rows))
    cfgs = ["full"] + [c for c in cfgs if c != "full"]  # control first
    bss = sorted({r["batch_size"] for r in rows})
    for L in ["32K", "64K", "128K"]:
        sub = [r for r in rows if r["length"] == L]
        if not sub:
            continue
        out += ["", f"Decode tokens/s, {L} (OOM = does not fit; blank = not run)", "",
                "| Config | " + " | ".join(f"B={b}" for b in bss) + " |", "|---|" + "---:|" * len(bss)]
        for c in cfgs:
            cell = {}
            for r in sub:
                if r["config"] == c:
                    cell[r["batch_size"]] = "OOM" if r.get("oom") else f"{r['decode_tokens_per_s']:.0f}"
            out.append(f"| {c} | " + " | ".join(cell.get(b, "") for b in bss) + " |")
    out += ["", "Max batch that fits / best decode tokens/s (at that batch) / ratio vs own full cache", "",
            "| Length | Config | Max batch | Best tok/s | Batch | vs full |", "|---|---|---:|---:|---:|---:|"]
    for L in ["32K", "64K", "128K"]:
        best = {}
        for c in cfgs:
            ok = [r for r in rows if r["length"] == L and r["config"] == c and not r.get("oom")]
            if ok:
                b = max(ok, key=lambda r: r["decode_tokens_per_s"])
                best[c] = (max(r["batch_size"] for r in ok), b["decode_tokens_per_s"], b["batch_size"])
        for c, (mx, tps, bb) in best.items():
            ratio = f"{tps / best['full'][1]:.2f}×" if "full" in best else "n/a"
            out.append(f"| {L} | {c} | {mx} | {tps:.0f} | {bb} | {ratio} |")
    return "\n".join(out)


def main():
    raw = Path(sys.argv[1])
    rep = "replicated" in raw.name  # run_throughput_official_replicated.sh: prefill 1 sequence, copy its cache
    for method, fn, impl in [
        ("duoattention", duo, "mit-han-lab/duo-attention@fe93c31 static KV cache, batched by scripts/bench_duoattention_official_batch.py"),
        ("kivi", kivi, "jy-yuan/KIVI@876b4d2 LlamaForCausalLM_KIVI (group 32, residual 128), scripts/bench_kivi_official.py"),
        ("snapkv", snapkv, "official SnapKV selection (FasterDecoding/SnapKV@e216ddc) ported to Transformers 5.2, scripts/bench_snapkv_official.py"),
    ]:
        rows = fn(raw)
        if not rows:
            print(f"(no {method} results)")
            continue
        # kivi_official/throughput_... already holds the earlier 32K-only batch run (fp16 vs KIVI-2, B<=8); keep it.
        prefix = "throughput-sweep" if method == "kivi" else "throughput"
        if rep:
            prefix = "throughput-replicated"
        d = ROOT / "methods" / f"{method}_official" / f"{prefix}_Llama-3.1-8B-Instruct_{method}-official"
        (d / "raw").mkdir(parents=True, exist_ok=True)
        for f in (raw / method).rglob("*"):
            if f.is_file():
                dst = d / "raw" / f.relative_to(raw / method)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
        summary = dict(model="meta-llama/Llama-3.1-8B-Instruct", gpu="1x A100-SXM4-80GB (GCP Spot, us-east5-a)",
                       units="GB = 1e9 bytes; ttft_s = prefill of the whole batch; tpot_ms = ms per decode step; "
                             "decode_tokens_per_s = batch_size * 1000 / tpot_ms",
                       prefill_mode="bs1_replicated" if rep else "batched",
                       implementation=impl, batch_sizes=sorted({r["batch_size"] for r in rows}), results=rows)
        if rep:
            summary["units"] += ("; prefill_mode bs1_replicated: ONE sequence is prefilled and its (compressed) cache "
                                 "copied to the batch, so ttft_s is the single-sequence prefill and the largest batch "
                                 "is set by cache memory, not by one-pass prefill activations")
        (d / "summary.json").write_text(json.dumps(summary, indent=2))
        print(tables(method, rows), "\n")


if __name__ == "__main__":
    main()
