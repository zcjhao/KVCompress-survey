"""RULER accuracy for the official SnapKV code (scripts/snapkv_official), query-aware.

Same examples, prompt tokens, greedy decoding and scoring as eval_ruler.py (prompts are built with the
kvpress pipeline's own preprocess). The difference: context AND question are prefilled together, so
SnapKV's observation window (the last 32 prompt tokens) contains the question, as in the SnapKV paper.
kvpress instead compresses the context before the question arrives.

The budget is `compression_ratio` of the whole prompt (context + question, which is ~99.9% context).

    python scripts/eval_ruler_snapkv_official.py --context-length 32768 --per-task 50 --compression-ratio 0.5
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from transformers import DynamicCache, pipeline

from common import DEFAULT_MODEL, REPO_ROOT, RULER_SOURCES, cache_bytes, env_info, kv_bytes_per_token, set_seed
from eval_ruler import load_split, score
from snapkv_official import enable_snapkv, set_budget
from snapkv_official.port import KERNEL_SIZE, POOLING, WINDOW_SIZE


@torch.inference_mode()
def answer(pipe, row, ratio):
    model = pipe.model
    inputs = pipe.preprocess(row["context"], [row["question"]], row["answer_prefix"], max_context_length=10**9)
    ids = torch.cat([inputs["context_ids"], inputs["questions_ids"][0]], dim=1).to(model.device)
    prompt_len = ids.shape[1]
    kept = set_budget(model, prompt_len, ratio)
    cache = DynamicCache()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=ids, past_key_values=cache, logits_to_keep=1)
    generated = [out.logits[0, -1].argmax()]
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0
    kv_tokens, kv = cache.get_seq_length(), cache_bytes(cache)
    del out

    stop = model.generation_config.eos_token_id
    stop = stop if isinstance(stop, list) else [stop]
    t1 = time.perf_counter()
    for i in range(int(row["max_new_tokens"]) - 1):  # as kvpress generate_answer
        pos = torch.tensor([[prompt_len + i]], device=model.device)
        out = model(input_ids=generated[-1].view(1, 1), past_key_values=cache, position_ids=pos, logits_to_keep=1)
        generated.append(out.logits[0, -1].argmax())
        if generated[-1].item() in stop:
            break
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    text = pipe.tokenizer.decode(torch.stack(generated), skip_special_tokens=True)
    return text, {
        "context_tokens": inputs["context_ids"].shape[1],
        "question_tokens": inputs["questions_ids"][0].shape[1],
        "output_tokens": len(generated),
        "budget_tokens": kept,
        "kv_cache_tokens": kv_tokens,
        "kv_cache_bytes": kv,
        "ttft_s": ttft,
        "tpot_ms": decode_s / max(len(generated) - 1, 1) * 1e3,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--context-length", type=int, default=32768, choices=sorted(RULER_SOURCES))
    p.add_argument("--per-task", type=int, default=50)
    p.add_argument("--compression-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    set_seed(args.seed)
    split, ids = load_split(args.context_length, args.seed, args.per_task)
    repo, revision = RULER_SOURCES[args.context_length]
    model_tag = args.model.split("/")[-1]
    run = f"ruler{args.context_length}_{model_tag}_snapkv-official_r{args.compression_ratio}_s{args.seed}"
    out_dir = Path(args.out) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    done = set()
    if pred_path.exists():
        good = []
        for line in pred_path.read_bytes().splitlines(keepends=True):
            try:
                done.add(json.loads(line)["sample_id"])
                good.append(line if line.endswith(b"\n") else line + b"\n")
            except (ValueError, KeyError, TypeError):
                pass
        pred_path.write_bytes(b"".join(good))

    ds = load_dataset(repo, str(args.context_length), split="test", revision=revision)
    todo = [i for i in ids if i not in done]
    print(f"{run}: {len(ids)} samples, {len(todo)} to run", flush=True)

    pipe = pipeline("kv-press-text-generation", model=args.model, device="cuda:0", dtype=torch.bfloat16,
                    model_kwargs={"attn_implementation": "sdpa"})
    enable_snapkv(pipe.model)
    started, t_start = datetime.now(timezone.utc), time.perf_counter()

    with pred_path.open("a") as f:
        for n, i in enumerate(todo, 1):
            row = ds[i]
            answers = row["answer"] if not isinstance(row["answer"], str) else __import__("ast").literal_eval(row["answer"])
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            pred, stats = answer(pipe, row, args.compression_ratio)
            rec = {"sample_id": i, "task": row["task"], "score": score(pred, list(answers), row["task"]), **stats,
                   "latency_s": time.perf_counter() - t0, "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                   "pred": pred, "answer": list(answers)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)

    with (out_dir / "invocations.jsonl").open("a") as f:
        f.write(json.dumps({"started": started.isoformat(), "wall_s": time.perf_counter() - t_start,
                            "samples": len(todo), "per_task": args.per_task}) + "\n")

    preds = pd.read_json(pred_path, lines=True)
    preds = preds[preds["sample_id"].isin(ids)]
    inv = pd.read_json(out_dir / "invocations.jsonl", lines=True)
    per_task = preds.groupby("task")["score"].mean().mul(100).round(2)
    summary = {
        "run": run,
        "config": vars(args),
        "implementation": "official SnapKV selection (FasterDecoding/SnapKV@e216ddc) ported to Transformers 5.2, "
                          "query-aware (context+question prefilled together); GQA scores averaged per KV head",
        "snapkv": {"window_size": WINDOW_SIZE, "kernel_size": KERNEL_SIZE, "pooling": POOLING},
        "dataset": {"repo": repo, "revision": revision, "config": str(args.context_length),
                    "split_file": f"splits/ruler{args.context_length}_s{args.seed}.json"},
        "n_samples": len(preds),
        "accuracy": round(preds["score"].mean() * 100, 2),
        "accuracy_per_task": per_task.to_dict(),
        "mean": preds[["context_tokens", "output_tokens", "budget_tokens", "kv_cache_tokens", "kv_cache_bytes",
                       "ttft_s", "tpot_ms", "latency_s"]].mean().round(4).to_dict(),
        "peak_memory_gb": round(preds["peak_memory_bytes"].max() / 1e9, 2),
        "kv_bytes_per_token_uncompressed": kv_bytes_per_token(pipe.model.config),
        "gpu_hours_logged": round(inv["wall_s"].sum() / 3600, 3),
        "compute_hours": round(preds["latency_s"].sum() / 3600, 3),
        "env": env_info(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(per_task.to_string())
    print(f"Overall accuracy: {summary['accuracy']}%  ->  {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
