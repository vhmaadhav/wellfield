# Nanbeige inference on T4

## What runs for each prompt

The RULER driver uses greedy decoding. The tokenizer applies the model's chat template with thinking disabled and adds the answer prefix. In `sgf_orb`, character offsets separate the body from the final question. The model processes the body in chunks. At the boundary, BM25 with query expansion chooses older sentences. The model rereads their tokens and short lead-ins together. It saves the selected sentences' pre-RoPE keys and values in the recall pool, then processes the question.

The physical layers run twice with a normalization between passes. The two passes share weights and have separate KV histories. Within each cache layer, queries attend to the anchor, compressed wells, recalled records, recent history and the causal portion of the new block. Keys stay unrotated in storage because positions move. Once the frame fills, wells are sorted and spaced by age. Their attention scores include a log-mass bias.

An absorb runs **after** all layers finish a chunk or decode step. It filters sink IDs from tokens leaving the recent window and promotes the rest to unit-mass wells. When the well budget overflows, each head finds its cheapest partner under Ward distance, chooses sources, follows chains to their surviving targets and updates the mass-weighted keys, values and positions. The first token comes from the last prompt logits. Subsequent forward calls normally process one token each.

## What changed in the default path

- **Projection work.** Pack Q/K/V and gate/up when the driver loads the model. Keep the FP32 residual stream and both passes. Skip the vocabulary projection when only cache updates are needed. Tokenize the document once and pass CPU IDs directly to the sink bookkeeping code.
- **Attention.** Reuse the causal mask per device. Broadcast K/V and the mask along the query group dimension during prefill. Keep groups together at decode. Batch the position sort and prefix maximum across cache layers. The optional NVRTC kernel handles rotate-half RoPE for concatenated keys and queries.
- **Merging.** Continue to form the FP32 Gram matrix one layer at a time. A warp reduces each row to the minimum Ward cost and first matching index, avoiding separate quadratic tensors for distances, weights and dead pairs. Batch source selection across the device, then update centroids a few layers at a time. Check that all heads have enough legal merges before writing any results. Larger overflows and incomplete rounds use the portable loop.
- **Fallback.** `--no-cuda-kernels` keeps the packed projections, grouped attention and shared frame calculations while using PyTorch RoPE and merge operations. The fast kernels use PyTorch's private `torch.cuda._compile_kernel` API and require a working CUDA toolkit. The default falls back if this API is missing or compilation fails. Floating-point reductions and matrix shapes can change rounding and greedy outputs.

## Optional tradeoffs

`--arm orb_compact` is for retrieval-heavy document questions. BM25 still sees the body. The model reads the template prefix, an instruction lead-in of `--pre-tokens`, the selected spans, the last `--W` body tokens and the tail in one ordered sequence with duplicates removed. It uses FullKV for this short prompt and has no gist wells. It can discard important facts, especially for global counting, summarization and weak lexical matches. Check `prompt_tokens` (original), `prefill_tokens` (fed to the model) and `prefill_s` separately. The reported token rate counts only tokens fed. There is no automatic switch to this mode.

## Hardware and alternatives

- The [T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/) list 320+ GB/s and 65 FP16 TFLOPS. From [the model dimensions](../sgf/SPEC.md), the projection weights read per generated token are approximately 13.6 GB in FP16 including the output head (estimate assuming one memory read per pass). At 320 GB/s this alone would take about 43 ms (estimate). The prompt matrix multiplies amortize those reads across many tokens.
- [PyTorch SDPA](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/attention.cpp) aligns and expands masks internally. With the measured model config, a 512 by 2048 example would require about 96 MiB per materialized FP16 mask with 48 query heads, versus 16 MiB with 8 KV heads (estimates). [FlashAttention on Turing](https://github.com/ssiu/flash-attention-turing) supports causal GQA but does not expose SGF's arbitrary per-head log-mass bias. Removing the bias changes the algorithm.
- [CUDA graphs](https://github.com/pytorch/pytorch/blob/v2.11.0/docs/source/notes/cuda.rst) require stable addresses and prohibit CPU synchronization during capture. This cache changes length, positions, sink counts and absorb decisions. A reusable full-step graph would need padded device-resident metadata and separate handling of absorb steps. Compiling each dynamic shape can be expensive for short runs.
- A speculative decode block must reproduce each token's frame and any intervening absorbs. A regular chunk pins the last query at the top of the frame and commits only once, so using it directly to verify many future tokens can change logits. Batching independent requests is useful for throughput but requires separate per-request cache state.
- Approximate nearest neighbors, reduced well budgets, larger chunks, loop skipping and low-bit KV storage can change long-context behavior. The default keeps the original chunk size, merge rule, loops and cache budgets. The reference and optimized jobs each run independent prompts on the two GPUs to avoid cross-device layer transfers.

## Reproduction

Each Kaggle result directory contains the plan, environment and stage return codes in `state.json` plus per-sample files in `out/`. Use the source commit listed in [RUNS.md](../RUNS.md) for a historical build. Use a fresh job name and a separate output path for each configuration.

```bash
export KAGGLE_USER=your_username
plan=$(python3 -c 'import json; print(json.dumps(json.load(open("results/inference_t4/fast/state.json"))["plan"]))')
python3 kaggle/sgf_nb/make_build.py perf sgf-t4-perf "$plan"
python3 tools/kaggle_preflight.py kaggle/build/perf
kaggle kernels push -p kaggle/build/perf --accelerator NvidiaTeslaT4
kaggle kernels status "$KAGGLE_USER/sgf-t4-perf"
kaggle kernels output "$KAGGLE_USER/sgf-t4-perf" -p /tmp/sgf-perf
python3 sgf/report.py /tmp/sgf-perf/out/*.jsonl
```

To run only tests, use a plan with `"stages": ["test"]` and a `budget_h`. Check `out/pytest.log` and all stage statuses. The wrapper saves exceptions to the result directory even when Kaggle reports a completed job.

## Answering a document question

Use a fast tokenizer with offsets and a local Nanbeige checkpoint on the GPU host. The command reads a UTF-8 file and returns JSON with the generated answer, input and retained token counts, startup, warm request and cold timings.

```bash
python3 -m sgf.answer --model /tmp/nb43 --document notes.txt --question 'When did the first trial start?'
```

For repeated requests, load the model once. Each call still processes the full input text through the tokenizer and retriever.

```python
from sgf.answer import DocumentQA

qa = DocumentQA("/tmp/nb43", context=96)
result = qa.ask(document, question, max_new=128)
print(result["pred"], result["wall_s"], result["prefill_tokens"])
```

The explicit document boundary keeps short questions and multiline queries intact. The optional context expands each selected span by that many tokens in both directions before coalescing overlaps. These additional tokens are outside the selection budget. A large context can raise both latency and memory use. RULER uses the same generator with its own prompt format and answer prefix.

### Million-token plan

The two GPU lanes run the same examples from the eight tasks in the repository's original 1M plan. One uses the compact default. The other sets `--compact-context 96`. The target is an answer within 60 s from an in-memory text request on an already loaded model, including tokenization, retrieval, prefill, decoding and detokenization. Use the result's actual prompt length because the benchmark target includes space reserved for generation. Dataset construction and model loading are separate stages.

```bash
export KAGGLE_USER=your_username
python3 kaggle/sgf_nb/make_build.py million sgf-t4-million "$(cat kaggle/plans/compact_1m.json)"
python3 tools/kaggle_preflight.py kaggle/build/million
kaggle kernels push -p kaggle/build/million --accelerator NvidiaTeslaT4
```

The optional `profile` stage in this plan measures the full SGF field separately on a shorter synthetic prompt with the actual weights. After a 4,608-token warmup, CUDA events time four 512-token chunks and 32 single-token steps with fixed inputs. Results are in `state.json` under `stages.profile.result`. Ranges are inclusive. For example, attention includes SDPA, and cache commit includes merging. Events include launch gaps and add instrumentation overhead. Use uninstrumented RULER wall times for speedup claims.

### Diagnosing successful retrieval followed by a broken answer

In the [original 1M run](../results/sgf_1m_v1/out/sgf_orb.jsonl), all reference values were present in the selected text for both the single-needle and multivalue examples. The model still missed a digit or repeated words. A high retrieval hit rate alone cannot establish answer quality. Review the actual predictions as well as RULER scores.

The optional `--recall-mass-cap 4` for `sgf_orb` changes the logit bias to `mass_bias * log(min(mass, 4))` only during reads with a nonempty recall pool. Four is an experimental setting. The stored centroid masses, merge rule, body prefill and reads without recall are unchanged. This isolates one possible source of interference. It cannot repair information already lost during compression.

The [paired diagnostic plan](../kaggle/plans/recall_cap_1m.json) also passes `--compare-recall-cap`. It copies the field after rehydration, reads the same question and decodes twice, once with the cap and once without. The JSONL stores both predictions and scores. These diagnostic timings include the extra cache copy and both generations and must be excluded from speed comparisons. The 60-second target is for the compact document path.
