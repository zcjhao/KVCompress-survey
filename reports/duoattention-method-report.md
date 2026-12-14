# Native DuoAttention — Method Report and Results Analysis

**Author:** Lin Zhang  
**Project:** COMS 6998 Scaling LLM, Fall 2026  
**Method:** DuoAttention-style retrieval/streaming heads with physically compacted KV caches  
**Model:** `meta-llama/Llama-3.1-8B-Instruct`  
**Experimental platform:** RunPod NVIDIA A100-SXM4-80GB  
**Total GPU time:** 43 GPU-hours (author-reported)

## 1. Method overview

Our implementation partitions the model's KV-head groups into **retrieval heads** and **streaming heads** using a frozen, pretrained DuoAttention head pattern. Retrieval heads keep the complete historical KV cache. Streaming heads maintain a compact cache consisting of the **first 128 sink tokens** and the **most recent 256 tokens**. During chunked prefill and autoregressive decoding, dropped middle-history KV entries are physically removed from the streaming cache rather than retained and masked.

The implementation is an independent functional PyTorch/Transformers adaptation, located in `native_methods/duoattention/`. Both the compressed model (`--mode native`) and its full-cache control (`--mode full`) run through the **same custom inference backend**. This pairing isolates the difference between the two KV-retention policies within the measured implementation.

The frozen head pattern is stored in `assets/duoattention_pattern/`; `configs/duoattention.json` supplies its location and checksum through `scripts/presses/duoattention_utils.py`. The source pattern contains 32 layers × 8 KV-head groups (256 groups total). With the target 50% KV reduction, the selected groups were:

| Context | Retrieval groups | Streaming groups | Sink / recent window |
|---|---:|---:|---|
| 32K | 126 | 130 | 128 / 256 tokens |
| 64K | 127 | 129 | 128 / 256 tokens |
| 128K | 127 | 129 | 128 / 256 tokens |

The original DuoAttention method [1] learns retrieval/streaming gates for KV-head groups with frozen model weights using synthetic multi-passkey retrieval, hidden-state distillation, and an L1 gate penalty. Our adaptation uses the released head scores rather than retraining these gates. In grouped-query attention (GQA), query heads sharing a KV head follow the same retention policy. With context length $T$ and retrieval-group fraction $p$, the idealized retained KV-byte fraction is $p+(1-p)\min(T,384)/T$, assuming equal head dimensions and precision. The actual budget is affected by the streaming buffers and the discrete number of KV groups. This is why we report both nominal budgets and measured physical KV retention. The goal is to test whether head-level compression preserves long-range retrieval while reducing memory and inference costs; this is a functional adaptation, not a claim of equivalence to the original optimized kernels.

## 2. Experimental setup

| Setting | Value |
|---|---|
| GPU | 1 × NVIDIA A100-SXM4-80GB (RunPod) |
| Precision | BF16 |
| Python / PyTorch | 3.11.18 / `2.14.1+cu130` |
| CUDA runtime / Transformers / kvpress | 13.0 / 5.2.0 / 0.5.5 |
| Dataset | `Jhc6880/ruler-long`, pinned revision `deda02ec4c98e4cd6197f4738b03a1070767abf1` |
| RULER split | Team's committed seed-0 splits, 13 tasks |
| RULER examples | 50/task at 32K and 64K; 20/task at 128K |
| Prefill chunk length | 512 tokens |
| KV compression targets | `r = 0.5` and `r = 0.75` (50% and 25% nominal KV retention) |
| Single-request performance protocol | Batch 1; 128 fixed decode steps; 3 repeats per context and mode |
| Batched throughput protocol | Static equal-length batches; 9 context/batch combinations; 128 fixed decode steps; 3 repeats per context, batch and mode |
| CUDA allocator for long-context runs | `PYTORCH_ALLOC_CONF=expandable_segments:True` |

**Full** always retains the complete KV history, even when the paired run configuration includes `--compression-ratio 0.5`. **Native** uses the budget-selected retrieval/streaming partition. The 32K accuracy results use the Flash Attention causal-bias fix, consistent with the 64K and 128K runs. The RULER evaluations use the same model, dataset revision and seed-0 splits across budgets. In this report, `r` denotes the nominal compression fraction, not the retention fraction. Single-request latency profiling and batched decoding throughput are measured using distinct benchmark protocols and reported separately.

## 3. RULER accuracy

### 3.1 Overall results

| Context length | Examples per mode | Full Attention | 50% KV budget | 25% KV budget | Difference vs Full (50% / 25%) |
|---|---:|---:|---:|---:|---:|
| 32K (32,768) | 650 | 88.68% | 85.19% | 42.60% | −3.49 / −46.08 pp |
| 64K (65,536) | 650 | 86.62% | 81.24% | 35.05% | −5.38 / −51.57 pp |
| 128K (131,072) | 260 | 77.69% | 67.69% | 7.92% | −10.00 / −69.77 pp |

We evaluate all 13 RULER tasks [9] across the three configurations, for 4,680 sample evaluations in total (1,560 per configuration, not 4,680 distinct examples). At the 50% budget, overall accuracy loss grows with context length. At the 25% budget, the degradation is much larger at every length, particularly at 128K. This demonstrates the accuracy cost of aggressive head-level compression in the tested GQA configuration.

### 3.2 Task-level observations

Selected per-task scores at the 50% KV budget, read directly from each run's `summary.json`:

| Context | Task | Full | Native | Change |
|---|---|---:|---:|---:|
| 32K | CWE | 27.80% | 0.40% | −27.40 pp |
| 32K | VT | 99.20% | 86.40% | −12.80 pp |
| 64K | VT | 96.80% | 67.20% | −29.60 pp |
| 64K | NIAH multi-value | 97.50% | 90.00% | −7.50 pp |
| 64K | QA 1 | 90.00% | 78.00% | −12.00 pp |
| 128K | NIAH multi-key 2 | 90.00% | 70.00% | −20.00 pp |
| 128K | NIAH multi-key 3 | 70.00% | 30.00% | −40.00 pp |
| 128K | NIAH multi-value | 96.25% | 82.50% | −13.75 pp |
| 128K | VT | 72.00% | 42.00% | −30.00 pp |

The three `niah_single_*` tasks all score **100%** in both modes at 32K and 64K. At 128K, Native scores **100% / 95% / 95%** on those tasks, versus **100% / 100% / 100%** for Full. This suggests that single-item retrieval is comparatively resilient under the tested head partition.

Multi-key retrieval and variable tracking are more sensitive at longer context. In particular, 128K `niah_multikey_3` drops by 40 pp and `vt` by 30 pp. A plausible interpretation is that longer-range or distributed evidence can become unavailable in the streaming groups, even while retrieval groups preserve full context. The results also show nonuniform effects: 128K `qa_2` is **55% Native versus 40% Full**, and both modes score **0% on 128K CWE**.

### 3.3 Accuracy under the 25% KV budget

At 128K, multi-query retrieval falls from 93.75% at the 50% budget to 5.00% at the 25% budget, and NIAH multi-key 1 falls from 85.00% to 0.00%. At the 25% budget, NIAH multi-key 2 and 3 score 0% at all three lengths; even the single-item retrieval tasks become sensitive at 128K (0%, 15%, and 0%). These results indicate that the smaller retrieval-group allocation can substantially weaken access to distant information.

## 4. Physical KV and peak GPU allocated memory

### 4.1 Single-request synthetic benchmark (50% budget)

The paired performance benchmark consists of **18 trials**: three context lengths × two modes × three repeats, using identical synthetic input tokens and fixed continuation token IDs for both modes. The following numbers are derived from `methods/duoattention_r0.5/performance/medians.csv` and `paired.csv`.

| Context | Full KV after prefill | Native KV after prefill | Physical KV saving | Peak PyTorch allocated: Full → Native | Peak allocated saving |
|---|---:|---:|---:|---:|---:|
| 32K | 4.295 GB | 2.139 GB | 50.19% | 21.068 → 18.912 GB | 10.23% |
| 64K | 8.590 GB | 4.287 GB | 50.10% | 26.034 → 21.731 GB | 16.53% |
| 128K | 17.180 GB | 8.548 GB | 50.24% | 35.967 → 27.335 GB | 24.00% |

The physical KV saving remains close to the target 50% at all three context lengths. The percentage reduction in **overall peak allocated memory** rises with context length, because the KV cache becomes a larger component of inference memory. Here **GB means decimal gigabytes** (10^9 bytes), and peak memory refers to PyTorch's measured peak allocations.

### 4.2 Physical retention and memory in RULER evaluation

The following values are from the RULER runs, not the fixed-length synthetic benchmark in Section 4.1. Mean physical retention is relative to full KV storage for the actual input sequence lengths; peak memory is the recorded peak for the 25% RULER run.

| Context | Mean retained KV (50% budget) | Mean retained KV (25% budget) | 25% budget mean KV bytes (decimal GB) | 25% budget peak memory (GB) |
|---|---:|---:|---:|---:|
| 32K | 49.83% | 24.74% | 1.041 | 17.594 |
| 64K | 49.91% | 24.67% | 2.096 | 19.246 |
| 128K | 49.76% | 24.83% | 4.224 | 22.731 |

Both budgets achieve physical compression close to their targets. The 25% results should not be treated as directly paired peak-memory savings against the synthetic benchmark in Section 4.1, because the workloads and sequence lengths differ.

## 5. TTFT and decode performance

### 5.1 Single-request benchmark (50% budget)

| Context | TTFT: Full → Native | TTFT speedup | Time per output token: Full → Native | Decode speedup |
|---|---:|---:|---:|---:|
| 32K | 7.658 → 5.978 s | 1.281× | 81.19 → 67.45 ms | 1.204× |
| 64K | 22.624 → 14.826 s | 1.526× | 142.65 → 93.73 ms | 1.522× |
| 128K | 75.647 → 41.936 s | 1.804× | 254.94 → 147.98 ms | 1.722× |

Both TTFT and decoding improve in the paired single-request benchmark, with the largest relative gains at 128K. The protocol times synchronized chunked prefill and first-token selection for TTFT, and averages 128 synchronized decode forwards for per-token latency. These results describe **same-backend single-request inference** on the RunPod A100, rather than a comparison of independent implementations or GPU providers.

### 5.2 Batched decoding throughput

We measure decoding throughput separately on one NVIDIA A100 SXM 80 GB with BF16 inference and static, equal-length batches. Each repetition uses identical synthetic prompt and continuation tokens across the two budgets and their matched Full Attention control. Each run times 128 forced decode steps after prefill. The table gives the median of three paired throughput ratios. The nominal 128K setting uses a 130,944-token prompt and reserves 128 positions for decoding.

**Batched decoding throughput.** Aggregate decode throughput relative to the matched Full Attention control at the same context length and batch size.

| Context | Batch size | 50% KV budget | 25% KV budget |
|---|---:|---:|---:|
| 32K | 1 | 1.156× | 1.358× |
| 32K | 2 | 1.466× | 1.899× |
| 32K | 4 | 1.685× | 2.582× |
| 32K | 8 | 1.946× | 3.383× |
| 64K | 1 | 1.496× | 1.995× |
| 64K | 2 | 1.706× | 2.658× |
| 64K | 4 | 1.842× | 3.216× |
| 128K | 1 | 1.714× | 2.655× |
| 128K | 2 | 1.845× | 3.188× |

All 81 trials (9 context/batch combinations × 3 modes × 3 repeats) completed successfully. At 32K and batch 8, aggregate decode throughput improves by 1.946× and 3.383× for the 50% and 25% budgets, respectively. The benchmark measures decode-only throughput on unpadded static batches, not end-to-end serving throughput. The batch-1 latency results in Section 5.1 use a distinct measurement protocol and should not be pooled with the throughput measurements. Raw trials and the paired ratios are recorded in `methods/duoattention_throughput/trials.jsonl` and `methods/duoattention_throughput/relative_throughput.csv`.

## 6. Key findings

1. **Physical compression is achieved:** at a nominal 50% budget, Native stores roughly half of the Full control's KV tensor bytes at 32K, 64K, and 128K.
2. **Accuracy changes depend on context and task:** overall accuracy differences are −3.49, −5.38, and −10.00 pp as context grows; simple needle retrieval is relatively robust, while some multi-key and tracking tasks show larger decreases.
3. **Total GPU memory benefits grow with context:** peak allocated memory is reduced by 10.23%, 16.53%, and 24.00% as KV occupies more of the working memory.
4. **The paired performance benefit grows with sequence length:** decode speedups increase from 1.204× at 32K to 1.722× at 128K, alongside larger TTFT improvements.

5. **The 25% budget introduces a steep accuracy cost:** RULER scores fall to 42.60%, 35.05%, and 7.92% at 32K, 64K, and 128K, despite achieving roughly 75% physical KV compression.
6. **Batching increases measured decode-throughput gains:** across the tested combinations, the maximum measured speedups are 1.946× at the 50% budget and 3.383× at the 25% budget, both at 32K and batch size 8.

Taken together, these results quantify an **accuracy–KV storage–latency–throughput trade-off**. In this setup, the 50% budget provides a more balanced operating point for retrieval accuracy, while the 25% budget prioritizes compression and decoding efficiency at substantial accuracy cost.

## 7. Reproduction and archived artifacts

Run from the repository root in the locked project environment, with access to the Llama model:

```bash
source .venv/bin/activate
export HF_HOME=/path/to/persistent/hf
export PYTORCH_ALLOC_CONF=expandable_segments:True

python -m native_methods.duoattention.preflight
python -m unittest discover -s tests/native_duoattention -v

python -m native_methods.duoattention.runner --mode full \
  --context-length 32768 --per-task 50 --compression-ratio 0.5 \
  --chunk-size 512 --out /path/to/new-ruler-results
python -m native_methods.duoattention.runner --mode native \
  --context-length 32768 --per-task 50 --compression-ratio 0.5 \
  --chunk-size 512 --out /path/to/new-ruler-results

python -m native_methods.duoattention.bench_performance \
  --mode both --lengths 32768 65536 131072 \
  --repeats 3 --decode-tokens 128 --chunk-size 512 \
  --out /path/to/new-performance-results
```

For RULER at 64K use `--context-length 65536 --per-task 50`; for 128K use `--context-length 131072 --per-task 20`. Output paths above are new destinations to preserve the archived results.

**Results directory:** `methods/duoattention_r0.5/`

- `ruler32768_*`, `ruler65536_*`, `ruler131072_*`: Native results with `predictions.jsonl`, `summary.json`, `run_config.json`, and `invocations.jsonl`.
- `full_control/`: paired Full Attention RULER results at each context length.
- `performance/`: the 18 raw benchmark trials, mode medians, paired comparisons, and configuration.
- `code_sha256.txt`: archived source fingerprints; the recorded benchmark hashes match the submitted core implementation files.

See [`methods/duoattention_r0.5/README.md`](../methods/duoattention_r0.5/README.md) for the compact result summary, [`native_methods/duoattention/README.md`](../native_methods/duoattention/README.md) for implementation details, and the [original DuoAttention project](https://github.com/mit-han-lab/duo-attention) for the source method and head pattern.

### 7.1 25% KV budget and batched throughput benchmarks

Use the following commands for the 25% RULER budget and the throughput sweep:

```bash
python -m native_methods.duoattention.runner --mode native \
  --context-length 32768 --per-task 50 --compression-ratio 0.75 \
  --chunk-size 512 --out /path/to/new-25pct-ruler-results

python -m native_methods.duoattention.bench_throughput \
  --chunk-size 512 --decode-tokens 128 --repeats 3 \
  --out /path/to/new-throughput-results
```

Use the same 64K and 128K RULER context/sample-count substitutions as above. The default throughput cells are 32K with batch sizes 1/2/4/8, 64K with batch sizes 1/2/4, and nominal 128K with batch sizes 1/2. Static batch inference is supported by `native_methods/duoattention/`, with throughput benchmarking in `native_methods/duoattention/bench_throughput.py` and corresponding integration tests.

Repository paths for the experiment artifacts (planned layout):

- `methods/duoattention_r0.75/`: the three 25% KV budget RULER run directories, including `summary.json`, `predictions.jsonl`, `run_config.json`, and `invocations.jsonl`.
- `methods/duoattention_throughput/`: `relative_throughput.csv`, `trials.jsonl`, and `config.json` for the batch sweep covering both budgets and Full Attention.

## 8. Native Sparse Attention (NSA)

Native Sparse Attention (NSA) learns which parts of the sequence each query should use. Its compression branch attends to learned summaries of earlier token blocks. The block-selection branch uses scores from the compressed attention to choose blocks and attends to their token-level keys and values. A sliding-window branch covers nearby tokens. Learned gates combine the three branch outputs. Query heads within a GQA group share the selected blocks, allowing the sparse kernel to reuse KV loads across the group. This design places sparsity in the attention operation during model training and keeps fine-grained retrieval available for selected regions [2].

Yuan et al. evaluate NSA on a 27B-parameter GQA mixture-of-experts model with 3B active parameters. On their selected LongBench tasks, NSA scores 0.469 versus 0.437 for the trained Full Attention baseline. At 64K, their Triton kernel comparison reports 9.0× and 6.0× speedups for attention forward and backward passes, respectively. Their 11.6× figure for decoding attention is an estimate derived from the volume of KV reads in the memory-bound regime. These results describe a model trained with NSA and a particular attention kernel setup. We include NSA in the literature comparison [2].

## 9. Literature comparison

 Eight representative papers on long-context efficiency. Cache capacity refers to stored KV bytes, while the attention read budget refers to the data accessed for an attention operation. The reported results use each paper’s own models, workloads, and baselines.

| Paper | Design choice | Assumption or requirement | Reported result | Limitation |
|---|---|---|---|---|
| DuoAttention [1] | Keep full history for retrieval KV groups and a bounded prefix-and-recent cache for streaming groups. | A checkpoint-specific profile learned on passkey retrieval identifies groups that need global history. | At 50% on Llama-3-8B-Instruct-Gradient-1048k, RULER averages 83.33 versus 83.28 for Full Attention. The paper reports up to 1.50× faster GQA decoding. | The static ranking can lose task-critical capacity at tighter budgets, and retained retrieval KV still grows with context. |
| NSA [2] | Train gated attention over compressed summaries, selected token blocks, and a local window. | Sparsity is learned with the model, and shared GQA block selections enable data reuse in the kernel. | Selected LongBench average of 0.469 versus 0.437 for Full Attention. At 64K, measured attention forward/backward gains are 9.0×/6.0×. | The published configuration depends on a trained sparse model and specialized kernels. Attention-kernel gains cover a narrower scope than total model latency. |
| StreamingLLM [3] | Keep the initial sink tokens and a rolling window for all heads. | Initial sinks stabilize windowed attention for pretrained checkpoints. | Stable language modeling over streams of up to 4 million tokens, with up to 22.2× speedup over sliding-window recomputation. | Direct access is restricted to the retained prefix and recent window. Streaming duration and accessible context are distinct quantities. |
| H₂O [4] | Evict tokens online while retaining recent tokens and tokens with large accumulated attention. | Historical attention is a proxy for future reuse. | Up to 3× throughput versus FlexGen on OPT in the reported serving experiments and up to a 1.9× latency speedup at equal batch size. | A token with low previous attention can become important to a later query after its KV has been evicted. |
| SnapKV [5] | Pool attention scores from a prompt-tail observation window and retain the highest-ranked KV positions per head. | The prompt tail provides a useful signal about which earlier tokens generation will use. | At 16K input, 3.6× generation speed and 8.2× memory efficiency relative to the paper’s baseline. | The fixed prefill selection can miss dependencies that arise later or when the observation window contains weak task cues. |
| Quest [6] | Rank KV pages for the current query using per-channel key extrema and load only the top pages. | Page-level upper bounds approximate which pages contain useful keys. | At 32K, 7.03× faster self-attention than FlashInfer. With 4-bit model weights, the reported end-to-end speedup is 2.23×. | Pages remain stored for possible future selection. The main saving is in reads, and retaining the full cache still incurs capacity cost. |
| KIVI [7] | Quantize keys per channel and values per token to 2 bits in groups, with a full-precision residual cache. | Keys and values have different outlier structure, and low-bit kernels can exploit the resulting layout. | 2.6× lower peak memory including weights, and 2.35–3.47× throughput on the evaluated workloads at larger supported batches. | The residual cache and quantization metadata limit the realized byte savings, especially on short contexts. |
| KVQuant [8] | Use pre-RoPE per-channel key quantization, sensitivity-weighted nonuniform codes, and separate outliers. | Calibration and specialized kernels are needed to exploit the low-bit format. | At 3 bits, less than 0.1 perplexity degradation on WikiText-2 and C4. The paper demonstrates 1 million tokens on one A100 80 GB and 10 million on eight GPUs with LLaMA-7B. | The reported capacity and perplexity measurements provide limited evidence about retrieval accuracy at those lengths. |

## 10. Comparison with the original DuoAttention results

Our measurements agree with Xiao et al. on the efficiency trend. At batch size 1 and the 50% KV budget, our decode throughput rises from 1.16× at 32K to 1.71× at nominal 128K relative to our own Full Attention control, compared with the paper’s reported GQA decoding speedup of up to 1.50×. Accuracy differs more substantially. In Appendix A.8, the authors report RULER changes of +0.69, −0.52, and +0.70 percentage points at 32K, 64K, and 128K relative to their own Full Attention baseline at the 50% budget. Our corresponding changes are −3.49, −5.38, and −10.00 points. Their RULER table uses Llama-3-8B-Instruct-Gradient-1048k, while our RULER runs use Llama-3.1-8B-Instruct and the project’s fixed splits. Appendix A.10 reports a closer accuracy match on Llama-3.1-8B-Instruct using LongBench (38.91 versus 39.01). The authors’ efficiency benchmark preallocates KV buffers, while our PyTorch implementation grows the retrieval cache during the run and measures matched static batches. These differences limit direct numerical comparison. The sharp drop at our 25% budget characterizes this GQA setup. The original paper’s main 25% long-context setting uses Llama-2-7B with multi-head attention [1].

## 11. Computational resources

The DuoAttention evaluation used approximately **43 GPU-hours in total**, as reported by the author. The archived formal benchmarks used one NVIDIA A100-SXM4-80GB GPU per run with BF16 inference. The 43 GPU-hours are the author-reported overall total, not a sum inferred from the archived successful trials.

## 12. Author contributions

Lin Zhang was responsible for the DuoAttention component, including method investigation, the PyTorch/Transformers adaptation with physically separated retrieval and streaming KV caches, matched Full Attention baseline construction, RULER evaluation at 50% and 25% KV budgets across 32K/64K/128K contexts, physical KV and GPU memory profiling, TTFT and decoding latency measurements, batched throughput benchmarking, result analysis, comparison with the original DuoAttention paper, Native Sparse Attention literature research, an eight-paper comparative survey, and the corresponding method report and paper sections.

## 13. AI tool use statement

OpenAI's GPT-6.2 Astra (as identified by the author) was used to assist with the DuoAttention experiments and with organizing the accompanying report.

## 14. References

1. Guangxuan Xiao et al. *DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads*. ICLR, 2025. [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/5c1ddd2e59df46fd2aa85c833b1b36ed-Paper-Conference.pdf)
2. Jingyang Yuan et al. *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*. ACL, 2025. [Paper](https://aclanthology.org/2025.acl-long.1126/)
3. Guangxuan Xiao et al. *Efficient Streaming Language Models with Attention Sinks*. ICLR, 2024. [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html)
4. Zhenyu Zhang et al. *H₂O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. NeurIPS, 2023. [Paper](https://papers.neurips.cc/paper_files/paper/2023/hash/6ceefa7b15572587b78ecfcebb2827f8-Abstract-Conference.html)
5. Yuhong Li et al. *SnapKV: LLM Knows What You are Looking for Before Generation*. NeurIPS, 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/28ab418242603e0f7323e54185d19bde-Abstract-Conference.html)
6. Jiaming Tang et al. *QUEST: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. ICML, 2024. [Paper](https://raw.githubusercontent.com/mlresearch/v235/main/assets/tang24l/tang24l.pdf#page=1)
7. Zirui Liu et al. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML, 2024. [Paper](https://proceedings.mlr.press/v235/liu24bz.html)
8. Coleman Hooper et al. *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*. NeurIPS, 2024. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/028fcbcf85435d39a40c4d61b42c99a4-Abstract-Conference.html)
9. Cheng-Ping Hsieh et al. *RULER: What’s the Real Context Size of Your Long-Context Language Models?* COLM, 2024. [Paper](https://openreview.net/pdf?id=kIoBbc76Sy)
