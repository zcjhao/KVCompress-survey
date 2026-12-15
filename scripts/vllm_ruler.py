"""RULER accuracy served by vLLM, on the baseline's examples with the baseline's exact prompt tokens.

Two uses (issue #6):
- full cache (--kv-cache-dtype auto): does a serving engine reproduce the kvpress harness (88.7% at 32K)?
- FP8 cache (--kv-cache-dtype fp8): does vLLM's own FP8 KV cache match our emulation in kv_quant.py (89.2%)?

    python vllm_ruler.py --context-length 32768 --per-task 1                      # smoke test, 13 examples
    python vllm_ruler.py --context-length 32768 --per-task 50                     # full cache
    python vllm_ruler.py --context-length 32768 --per-task 50 --kv-cache-dtype fp8

Runs in the vLLM environment (setup_vllm.sh), not the kvpress one. Prompts are rebuilt exactly as
kvpress 0.5.5 builds them (KVPressTextGenerationPipeline.preprocess: chat template, context and
question tokenized separately), then sent to vLLM as token ids. Every prompt is checked against the
context/question token counts that the kvpress run recorded for the same example, so a mismatch in
prompt construction stops the run instead of silently changing the benchmark.

Decoding is greedy with the same stop tokens and max_new_tokens as kvpress. Examples run in
batches (--chunk); each finished batch is appended to predictions.jsonl, so a preempted run resumes.
Per-example latency is not recorded: vLLM batches requests, so it would not be comparable with the
batch-1 harness. Speed is measured separately by vllm_throughput.py.
"""

import argparse
import ast
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "1")

from datasets import load_dataset  # noqa: E402
from transformers import AutoTokenizer, GenerationConfig  # noqa: E402

from common import DEFAULT_MODEL, REPO_ROOT, RULER_SOURCES, GpuEnergy, env_info, set_seed  # noqa: E402


def physical_gpu() -> int:
    """NVML index of the GPU this process uses. NVML ignores CUDA_VISIBLE_DEVICES, so without this a job
    pinned to GPU 1 would read GPU 0's energy. run_vllm_2gpu.sh sets CUDA_DEVICE_ORDER=PCI_BUS_ID so
    CUDA and NVML number the GPUs the same way."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return int(first) if first.isdigit() else 0

CONTROL_CHARS = re.compile(r"[\x00-\x1f]")

# The kvpress runs each vLLM run is compared with, example by example.
REFERENCE_RUNS = {
    "auto": "baselines/ruler{L}_Llama-3.1-8B-Instruct_none_r0.0_s0",
    "fp8": "methods/fp8_r0.5/ruler{L}_Llama-3.1-8B-Instruct_fp8_r0.5_s0",
}


def score(pred: str, answers: list[str], task: str) -> float:
    """Same as eval_ruler.score (copied: eval_ruler imports kvpress, which this environment lacks)."""
    pred = CONTROL_CHARS.sub("", pred.strip()).strip().lower()
    hits = [a.lower() in pred for a in answers]
    if task.startswith("qa"):
        return float(any(hits))
    return sum(hits) / len(hits)


def load_split(context_length: int, seed: int, per_task: int) -> tuple[dict, list[int]]:
    """Same as eval_ruler.load_split."""
    path = REPO_ROOT / "splits" / f"ruler{context_length}_s{seed}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; use --seed 0 and don't regenerate the split files.")
    split = json.loads(path.read_text())
    ids = [i for order in split["order"].values() for i in order[:per_task]]
    return split, sorted(ids)


def kvpress_prompt_ids(tokenizer, context: str, question: str, answer_prefix: str) -> tuple[list[int], list[int]]:
    """Token ids exactly as kvpress 0.5.5's pipeline builds them for a model with a chat template."""
    separator = "#" * (len(context) + 10)
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": context + separator}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    context_text, question_suffix = templated.split(separator)
    context_ids = tokenizer.encode(context_text, add_special_tokens=False)
    question_ids = tokenizer.encode(question + question_suffix + answer_prefix, add_special_tokens=False)
    return context_ids, question_ids


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file, dropping a torn last line left by a preemption."""
    if not path.exists():
        return []
    rows, lines = [], path.read_bytes().splitlines()
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    if len(rows) != len(lines):
        print(f"Dropping {len(lines) - len(rows)} unreadable line(s) from {path}")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--context-length", type=int, default=32768, choices=sorted(RULER_SOURCES))
    p.add_argument("--per-task", type=int, default=50)
    p.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "fp8"],
                   help="auto = model dtype (BF16, full cache); fp8 = E4M3 with scale 1.0, as in presses/fp8.py")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=32, help="examples per vLLM generate() call (and per save)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--no-token-check", action="store_true",
                   help="skip the check against the kvpress run's token counts (only for a model with no reference run)")
    p.add_argument("--out", default=str(REPO_ROOT / "results"))
    args = p.parse_args()

    set_seed(args.seed)
    split, ids = load_split(args.context_length, args.seed, args.per_task)
    repo, revision = RULER_SOURCES[args.context_length]
    if (split["dataset"], split["revision"]) != (repo, revision):
        raise SystemExit(f"Split file was made from {split['dataset']}@{split['revision']}, not {repo}@{revision}")

    model_tag = args.model.split("/")[-1]
    run = f"vllm_ruler{args.context_length}_{model_tag}_kv-{args.kv_cache_dtype}_s{args.seed}"
    out_dir = Path(args.out) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    done = {r["sample_id"] for r in read_jsonl(pred_path)}

    # The kvpress run on the same examples: token counts to check against, and outputs to compare with.
    ref_dir = REPO_ROOT / REFERENCE_RUNS[args.kv_cache_dtype].format(L=args.context_length)
    ref = {r["sample_id"]: r for r in read_jsonl(ref_dir / "predictions.jsonl")}
    if not ref and not args.no_token_check:
        raise SystemExit(f"No reference predictions in {ref_dir}; pass --no-token-check to run without the check.")

    ds = load_dataset(repo, str(args.context_length), split="test", revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    gen_config = GenerationConfig.from_pretrained(args.model)
    eos = gen_config.eos_token_id if isinstance(gen_config.eos_token_id, list) else [gen_config.eos_token_id]

    todo = [i for i in ids if i not in done]
    print(f"{run}: {len(ids)} samples ({args.per_task}/task), {len(ids) - len(todo)} already done, {len(todo)} to run")

    # Build and check every prompt before loading the model, so a mismatch fails in seconds.
    prompts = {}
    max_prompt = 0
    for i in todo:
        row = ds[i]
        context_ids, question_ids = kvpress_prompt_ids(tokenizer, row["context"], row["question"], row["answer_prefix"])
        if not args.no_token_check:
            r = ref.get(i)
            if r is None:
                raise SystemExit(f"sample {i} is not in the reference run {ref_dir}")
            if (len(context_ids), len(question_ids)) != (r["context_tokens"], r["question_tokens"]):
                raise SystemExit(
                    f"sample {i}: prompt is {len(context_ids)} + {len(question_ids)} tokens, the kvpress run had "
                    f"{r['context_tokens']} + {r['question_tokens']}. Prompt construction differs from kvpress; fix it first."
                )
        prompts[i] = (context_ids + question_ids, len(context_ids), len(question_ids))
        max_prompt = max(max_prompt, len(context_ids) + len(question_ids))
    if todo:
        print(f"All {len(todo)} prompts match the kvpress token counts" if not args.no_token_check else "Token check skipped")

    from vllm import LLM, SamplingParams, __version__ as vllm_version

    max_new = max(int(ds[i]["max_new_tokens"]) for i in ids)
    max_model_len = min(max(max_prompt, args.context_length) + max_new + 64, tokenizer.model_max_length, 131072)
    llm_kwargs = dict(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,  # every prompt is computed from scratch, as in the harness
        seed=args.seed,
    )
    llm = LLM(**llm_kwargs) if todo else None
    energy = GpuEnergy(physical_gpu())
    started = datetime.now(timezone.utc)
    t_start = time.perf_counter()
    e_start = energy.read()

    with pred_path.open("a") as f:
        for c in range(0, len(todo), args.chunk):
            chunk = todo[c:c + args.chunk]
            params = [
                SamplingParams(temperature=0.0, max_tokens=int(ds[i]["max_new_tokens"]), stop_token_ids=eos,
                               skip_special_tokens=True, seed=args.seed)
                for i in chunk
            ]
            t0 = time.perf_counter()
            outs = llm.generate([{"prompt_token_ids": prompts[i][0]} for i in chunk], params, use_tqdm=False)
            wall = time.perf_counter() - t0
            for i, out in zip(chunk, outs):
                row = ds[i]
                answers = ast.literal_eval(row["answer"]) if isinstance(row["answer"], str) else list(row["answer"])
                pred = out.outputs[0].text
                rec = {
                    "sample_id": i,
                    "task": row["task"],
                    "score": score(pred, answers, row["task"]),
                    "context_tokens": prompts[i][1],
                    "question_tokens": prompts[i][2],
                    "output_tokens": len(out.outputs[0].token_ids),
                    "finish_reason": out.outputs[0].finish_reason,
                    "batch_wall_s": wall,
                    "batch_size": len(chunk),
                    "pred": pred,
                    "answer": answers,
                }
                if i in ref:
                    rec["ref_score"] = ref[i]["score"]
                    rec["same_output_as_ref"] = pred.strip() == ref[i]["pred"].strip()
                f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"  {c + len(chunk)}/{len(todo)}  last batch: {len(chunk)} examples in {wall:.1f} s")

    e_end = energy.read()
    with (out_dir / "invocations.jsonl").open("a") as f:
        f.write(json.dumps({"started": started.isoformat(), "wall_s": time.perf_counter() - t_start,
                            "samples": len(todo), "per_task": args.per_task,
                            "energy_j": None if e_start is None else e_end - e_start}) + "\n")

    rows = [r for r in read_jsonl(pred_path) if r["sample_id"] in set(ids)]
    invocations = read_jsonl(out_dir / "invocations.jsonl")
    tasks = sorted({r["task"] for r in rows})
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    per_task = {t: round(100 * mean([r["score"] for r in rows if r["task"] == t]), 2) for t in tasks}
    with_ref = [r for r in rows if "ref_score" in r]
    summary = {
        "run": run,
        "config": vars(args),
        "engine": {"vllm": vllm_version, **{k: v for k, v in llm_kwargs.items() if k != "model"}},
        "dataset": {"repo": repo, "revision": revision, "config": str(args.context_length),
                    "split_file": f"splits/ruler{args.context_length}_s{args.seed}.json"},
        "n_samples": len(rows),
        "accuracy": round(100 * mean([r["score"] for r in rows]), 2),
        "accuracy_per_task": per_task,
        "reference_run": str(ref_dir.relative_to(REPO_ROOT)),
        # The kvpress run's accuracy on exactly these examples, and how often the two agree.
        "reference_accuracy": round(100 * mean([r["ref_score"] for r in with_ref]), 2) if with_ref else None,
        "same_score_as_ref": round(100 * mean([r["score"] == r["ref_score"] for r in with_ref]), 2) if with_ref else None,
        "same_output_as_ref": round(100 * mean([r["same_output_as_ref"] for r in with_ref]), 2) if with_ref else None,
        "mean_output_tokens": round(mean([r["output_tokens"] for r in rows]), 2),
        "gpu_hours_logged": round(sum(i["wall_s"] for i in invocations) / 3600, 3),
        "energy_kj": round(sum(i.get("energy_j") or 0 for i in invocations) / 1e3, 1),
        "env": {**env_info(), "vllm": vllm_version, "nvml_gpu_index": physical_gpu()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for t, s in per_task.items():
        print(f"  {t:16s} {s:6.2f}")
    print(f"Overall accuracy: {summary['accuracy']}% (kvpress on the same examples: {summary['reference_accuracy']}%; "
          f"same score on {summary['same_score_as_ref']}% of examples)  ->  {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
