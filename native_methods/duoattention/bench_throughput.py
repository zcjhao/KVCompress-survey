"""Measure static-batch DuoAttention decode throughput against matched full KV."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import statistics
from pathlib import Path

CONTEXT_LIMIT = 131072
DEFAULT_CELLS = [(32768, 1), (32768, 2), (32768, 4), (32768, 8),
                 (65536, 1), (65536, 2), (65536, 4), (131072, 1), (131072, 2)]
MODES = [('full', 0.0), ('native', 0.5), ('native', 0.75)]


def parse_cell(value):
    try:
        length, batch = (int(part) for part in value.split(':'))
        if length < 1 or batch < 1:
            raise ValueError
        return length, batch
    except ValueError as exc:
        raise argparse.ArgumentTypeError('use positive CONTEXT:BATCH (for example 32768:2)') from exc


def build_plan(args):
    return {
        'method': 'aggregate decode tokens per second during fixed continuation forwards',
        'relative_gain': 'median of per-repetition native/full throughput ratios',
        'chunk_size': args.chunk_size,
        'decode_tokens': args.decode_tokens,
        'repeats': args.repeats,
        'seed': args.seed,
        'warmup_prompt_tokens': 512,
        'modes': [{'mode': mode, 'compression_ratio': ratio} for mode, ratio in MODES],
        'cells': [
            {'context_tokens': length, 'batch_size': batch,
             'prompt_tokens': min(length, CONTEXT_LIMIT - args.decode_tokens)}
            for length, batch in dict.fromkeys(args.cells)
        ],
    }


def relative_rows(plan, records):
    rows = []
    for cell in plan['cells']:
        length, batch = cell['context_tokens'], cell['batch_size']
        group = [r for r in records if (r['context_tokens'], r['batch_size']) == (length, batch)]
        oom = next((r for r in group if r['status'] == 'oom'), None)
        speeds = {(r['repeat'], r['mode'], r['compression_ratio_setting']): r['decode_tokens_per_s']
                  for r in group if r['status'] == 'ok'}
        for mode, ratio in MODES[1:]:
            paired = [speeds[rep, mode, ratio] / speeds[rep, 'full', 0.0]
                      for rep in range(1, plan['repeats'] + 1)
                      if (rep, mode, ratio) in speeds and (rep, 'full', 0.0) in speeds]
            complete = len(paired) == plan['repeats']
            rows.append({
                **cell, 'kv_budget': 1 - ratio, 'paired_repeats': len(paired),
                'status': 'ok' if complete else ('oom' if oom else 'incomplete'),
                'decode_throughput_speedup': round(statistics.median(paired), 6) if complete else None,
                'oom_mode': oom['mode'] if oom and not complete else None,
                'oom_compression_ratio': oom['compression_ratio_setting'] if oom and not complete else None,
            })
    return rows


def record_trial(out_dir, records, row):
    with (out_dir / 'trials.jsonl').open('a') as handle:
        handle.write(json.dumps(row) + '\n')
    records.append(row)


def benchmark_cell(plan, cell, model, out_dir, records):
    import gc

    import torch

    from native_methods.duoattention.bench_performance import generate_inputs, run_once

    length, batch, prompt_tokens = (cell[key] for key in ('context_tokens', 'batch_size', 'prompt_tokens'))
    previous = [r for r in records if (r['context_tokens'], r['batch_size']) == (length, batch)]
    if any(row['status'] == 'oom' for row in previous):
        return
    done = {(r['repeat'], r['mode'], r['compression_ratio_setting']) for r in previous}
    print(f'Context {length}, prompt {prompt_tokens}, batch {batch}', flush=True)
    warm_length = min(prompt_tokens, plan['warmup_prompt_tokens'])
    warm_prompt, warm_decode = generate_inputs(
        model.config.vocab_size, warm_length, 4, plan['seed'] + 999, batch)

    # Repeat zero is unmeasured. With three repetitions, each mode leads once.
    for rep in range(plan['repeats'] + 1):
        offset = max(0, rep - 1) % len(MODES)
        order = [item for item in MODES[offset:] + MODES[:offset] if (rep, *item) not in done]
        if not order:
            continue
        seed = plan['seed'] + length * 37 + batch * 101 + rep
        decode_tokens = plan['decode_tokens'] if rep else 4
        trial_length = prompt_tokens if rep else warm_length
        prompt, continuation = (generate_inputs(
            model.config.vocab_size, trial_length, decode_tokens, seed, batch)
            if rep else (warm_prompt, warm_decode))
        for mode, ratio in order:
            meta = {**cell, 'repeat': rep, 'mode': mode, 'compression_ratio_setting': ratio,
                    'input_seed': seed if rep else plan['seed'] + 999}
            print(f'  rep {rep}/{plan["repeats"]} {mode} r={ratio}', flush=True)
            oom = None
            try:
                result = run_once(model, mode, ratio, trial_length, decode_tokens,
                                  plan['chunk_size'], prompt, continuation, budget_length=length)
            except torch.cuda.OutOfMemoryError as exc:
                oom = str(exc)
            if oom is not None:
                gc.collect()
                torch.cuda.empty_cache()
                record_trial(out_dir, records, {**meta, 'status': 'oom', 'error': oom})
                print('  CUDA out of memory; moving to next context/batch pair', flush=True)
                return
            if rep:
                record_trial(out_dir, records, {**result, **meta, 'status': 'ok'})


def run(plan, out_dir):
    import torch

    if torch.cuda.device_count() != 1 or 'A100-SXM4-80GB' not in torch.cuda.get_device_name(0):
        raise SystemExit('Use one NVIDIA A100-SXM4-80GB, as in the accuracy experiments.')
    from native_methods.duoattention.runner import model_and_pipe
    from native_methods.duoattention.bench_performance import ROOT, sha256_file
    from common import DEFAULT_MODEL, env_info

    sources = [Path(__file__), Path(__file__).with_name('bench_performance.py'),
               Path(__file__).with_name('attention.py'), Path(__file__).with_name('dual_cache.py'),
               Path(__file__).with_name('runner.py'), ROOT / 'scripts/common.py',
               ROOT / 'scripts/presses/duoattention_utils.py',
               ROOT / 'configs/duoattention.json', ROOT / 'assets/duoattention_pattern/full_attention_heads.tsv',
               ROOT / 'assets/duoattention_pattern/config.json']
    info = {'plan': plan, 'model': DEFAULT_MODEL, 'env': env_info(),
            'allocator_config': os.environ.get('PYTORCH_ALLOC_CONF'),
            'source_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in sources}}
    config = out_dir / 'config.json'
    if config.exists():
        if json.loads(config.read_text()) != info:
            raise SystemExit('Run settings, source files or GPU environment changed. Use a new --out directory.')
    else:
        staged = config.with_suffix('.json.tmp')
        staged.write_text(json.dumps(info, indent=2) + '\n')
        staged.replace(config)
    trial_file = out_dir / 'trials.jsonl'
    records = [json.loads(line) for line in trial_file.read_text().splitlines()] if trial_file.exists() else []
    existing = relative_rows(plan, records)
    if any(row['status'] == 'incomplete' for row in existing):
        model = model_and_pipe(DEFAULT_MODEL).model
        if any(c['prompt_tokens'] + plan['decode_tokens'] > model.config.max_position_embeddings
               for c in plan['cells']):
            raise RuntimeError('Planned sequence exceeds the model context limit')
        for cell in plan['cells']:
            if any((r['context_tokens'], r['batch_size'], r['status'])
                   == (cell['context_tokens'], cell['batch_size'], 'incomplete') for r in existing):
                benchmark_cell(plan, cell, model, out_dir, records)

    relative = relative_rows(plan, records)
    output = out_dir / 'relative_throughput.csv'
    staged = output.with_suffix('.csv.tmp')
    with staged.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(relative[0]))
        writer.writeheader()
        writer.writerows(relative)
    staged.replace(output)
    print(f'Saved {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells', nargs='+', type=parse_cell, default=DEFAULT_CELLS,
                        metavar='CONTEXT:BATCH')
    parser.add_argument('--chunk-size', type=int, default=512)
    parser.add_argument('--decode-tokens', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261101)
    parser.add_argument('--out', type=Path, default=Path('/workspace/duoattention-throughput'))
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without using the GPU')
    args = parser.parse_args()
    if args.chunk_size < 1 or not 1 <= args.decode_tokens <= CONTEXT_LIMIT - 4 or args.repeats < 1:
        parser.error('use positive chunk size and repetitions, and 1 to 131068 decode tokens')
    if any(length < 4 or length > CONTEXT_LIMIT for length, _ in args.cells):
        parser.error('context lengths must be between 4 and 131072')
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f'A benchmark is already using {args.out}') from exc
        run(plan, args.out)


if __name__ == '__main__':
    main()
