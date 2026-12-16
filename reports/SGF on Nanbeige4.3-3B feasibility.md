# Semantic Gravity Fields (arXiv 2612.17084) on Nanbeige4.3-3B: can we build it?

Date: 2026-12-13. Sources at the end. Every number is labelled **[paper]** (from the SGF paper, self-reported),
**[measured]** (read from a file: model config or safetensors index) or **[estimate]**.

## Verdict

**Yes, an SGF-style cache can be built for Nanbeige4.3-3B, but it would be a reimplementation of the idea, not a
reproduction of the paper.**

- The paper describes the **field** (the fixed-size cache tier) in enough detail to rebuild: keys stored before
  RoPE, mass-weighted centroid merging, a logit bias that grows with mass, and the exact read-position frame
  formulas.
- The paper withholds the parts that make the numbers work. These are the full merge-cost function, the gates that
  decide what orbital memory stores, the scoring that picks records to recall, and the config values. SGF is
  **patent pending and no code is released** (paper §1 "Scope and disclosure", §11). We would design those parts
  ourselves.
- For Nanbeige the gain is **memory**, not context length. Nanbeige4.3-3B is already trained to 512K. Its KV cache is
  heavy: **176 KiB per token [measured from config.json]**, about 29× Gemma 4 E2B's 6,144 B/token [paper]. At 512K
  full KV needs about 88 GiB. An SGF-style field of about 1–2K slots stays near **180–360 MiB at every length
  [estimate]**.
- Expect it to run **slower than full KV**. The paper's SGF decodes at about 51 tok/s against 131–190 for full KV, and
  prefills at 720–1,000 tok/s against 5,000–25,000 [paper, §10].

## What the paper gives and what it holds back

| Part | Disclosed? | What we would do |
|---|---|---|
| Layout per layer: `[anchor][gist wells][recalled pool][bridge][window][token]`, each with a fixed max size | Yes (§3.1) | Implement as described |
| Keys stored pre-RoPE: `k_pre = k_post·cos − rot(k_post)·sin` (exact inverse) | Yes (§3.1) | Implement; unit-test the round trip |
| Merge: `M' = Mi+Mj`, κ, ν, p as mass-weighted means; pair = lowest cost, main term = pre-RoPE key distance | Main term only | Key distance plus our own terms: protect recently attended wells, merge heavy wells last |
| "Additive logit bias that grows with mass" | Form withheld | `+log M`. This is exactly equivalent to M identical keys (Token Merging's proportional attention, AsymKV) |
| Sink filtering at absorb (punctuation, template markup, special tokens) | Yes | Token-class filter from the tokenizer |
| Read-position frame `[0, A+S]`, age map, min-gap spacing, query pinned at `A+S` | Yes, with formulas (§3.2) | Implement as written |
| Stale-well replacement, monopoly release, online topic codebook | Described, not specified | Leave out at first; add only if the error analysis asks for them |
| Orbital memory write gates (one uses the model's surprisal) | Withheld | Sentence units; keep a unit if its mean surprisal is high or it holds a number or proper noun |
| Recall selection (word rarity, attention, links, time, updates) | Withheld | BM25 over content words, then rerank with an attention probe |
| Rehydration: re-prefill `[system][preceding span][record]` in a second context, keep only the record's K/V, place it behind the window | Yes (§3.4) | Implement as described: a second cache on the same weights |
| Config (window, wells per head, frame span S, budgets) | Mostly withheld | Tune on short RULER runs, then freeze, as the paper did |

The paper also has no component ablations, no merging baseline (AsymKV, KVSlimmer, InfiniPot, LaCache) and
5 samples per task beyond 128K. All of its results are self-reported (§10). A field-only vs field+recall ablation on
Nanbeige would add something the paper does not have.

## What the search found (2026-12-13, three days after the paper was posted)

- **Code: none.** GitHub has nothing for "Semantic Gravity Fields" or "SemGrav". The only artifacts are the paper and a
  reference package of plans, hashes and answers on semgrav.ai. The authors offer to run your inputs, or an NDA
  evaluation (§11).
- **Discussion: hype, no replication.** The main X post (bebuu_ai, about 100 likes) repeats the abstract. Replies
  mention Fujitsu's PHOTON KV as a similar tiered idea. One reply asks the right question: is the 19 MB a full cache
  or a summary? (It is a summary: merged centroids plus text on disk.) Reddit has no thread on it yet.
- **Open relatives with code, useful as baselines or building blocks:**
  - KVSlimmer (asymmetric KV merging, the paper's "nearest prior work"): `github.com/lianjunl13-sudo/KVSlimmer`
  - NVIDIA kvpress (about 1.3K stars, many compression "presses", HF transformers): `github.com/NVIDIA/kvpress`.
    It hooks standard model classes, so Nanbeige's custom loop attention probably needs our own Cache class instead.
  - InfiniPot-V (fixed-budget compaction, streaming): `github.com/aiha-lab/InfiniPot-V`
  - Papers: D2O (2406.13035), AsymKV / local KV asymmetry (2506.05410), LaCache (2507.14204), GRKV (2605.31105),
    FreqKV (2505.00570), SemantiCache (2603.14303), SeKV (2606.31145).
- **Nanbeige ecosystem:** llama.cpp has supported the looped `nanbeige` architecture upstream since PR #25994
  (merged 2026-07-27). There is an official `Nanbeige/Nanbeige4.3-3B-GGUF`. Community engines include
  `phongndo/nanbeige-metal` (C++/Metal), `keinebenutzer/mini_strata` (4 GB VRAM fork) and `gillasg/loopscope` (loop
  instrumentation).

## Nanbeige4.3-3B facts that matter here

From `config.json` and `modeling_nanbeige.py` [measured]:

- 22 physical layers × `num_loops = 2` = **44 cache layers**. `NanbeigeLoopAttention` gives each loop its own KV cache
  index (`loop_idx * 22 + layer_idx`). The second pass over a layer has different K/V from the first.
- **Every layer uses global attention.** There are no sliding-window or KV-sharing layers, so the field has to serve all
  44. On E2B it only served 3 of 35 layers.
- GQA: 48 query heads, **8 KV heads**, head_dim 128. RoPE uses the rotate-half convention with `rope_theta = 1.2e8`.
  `max_position_embeddings = 524,288`.
- Weights: 8,339,601,408 bytes in bf16 (7.77 GiB). The model needs `trust_remote_code`. The license is Apache-2.0.
- The cache API is `past_key_value.update(k, v, cache_layer_idx, {"sin","cos","cache_position"})`, with keys already
  rotated. So a custom `Cache` subclass gets everything it needs to de-rotate exactly.

KV size by context:

| Context | Full KV bf16 (176 KiB/token) | SGF-style field, 1K–2K slots [estimate] |
|---|---|---|
| 4K | 0.69 GiB | 176–352 MiB |
| 32K | 5.5 GiB | same |
| 128K | 22 GiB | same |
| 512K (trained max) | 88 GiB | same |
| 1M | 176 GiB | same, plus orbital text on disk (paper: a few MB to 52 MB at 4M) |

Our hardware for comparison [estimate]. On an 8 GB RTX 4060 with Q4 weights (about 2.8 GB), full KV tops out
around 24K tokens (bf16 KV) or about 48K (q8 KV). A flat field is what would make 512K usable on a consumer GPU.

## What changes from Gemma 4 E2B

1. **About 29× more KV per slot.** The field budget has to be about 1–2K slots in total, not per layer, to stay in the
   hundreds of MB.
2. **The loop.** Loop-2 queries were trained against exact loop-2 keys. Merging the two loop caches independently may
   cost more than on a plain model. Measure the loss per loop, and try a larger budget for loop 1 or loop 2.
3. **The trained context is already 512K.** "Beats full KV at 128K" (87.1 vs 72.5 on E2B) came largely from E2B's full KV
   degrading. Nanbeige may not degrade the same way. Below 512K, also test an identity position map against the frame.
4. **An agentic model.** Its real inputs are code and tool outputs, where exact recall matters more than in RULER.
   Add a code or tool-trace needle test, not only RULER.

## Plan

Build it in its own folder or repo, not in the InklingLoop engine. Phase 1 is PyTorch on HF transformers. A port to
llama.cpp or our own engine waits until the method beats the baselines.

**Phase 0: harness and baselines (Kaggle T4, or Modal L4 if fp16 fails)**

- Load Nanbeige4.3-3B in HF.
  - T4 has no bf16 tensor cores, so first check fp16 against bf16 (KL on 64 × 2K tokens, run on L4).
  - Use Modal L4 if fp16 overflows.
- Generate RULER (13 tasks, Nanbeige tokenizer, fixed seed).
- Full-KV baseline at 4K–32K. 32K fits on one 16 GB T4 only barely (7.8 + 5.5 GiB), so split it over 2 T4s.
- Run a sinks + recent-window baseline at equal memory.

**Phase 1: the field (disclosed part)**

- Write `SGFCache(Cache)` with these parts:
  - de-rotate on `update`;
  - per-(cache layer, KV head) tiers;
  - a sink filter on absorb;
  - batched GPU merges (many pairs per absorb, from nearest-neighbour lists);
  - frame read positions, with `position_ids` pinned at `A+S` for the query;
  - a `+log M` bias through a float additive mask.
- Tests come first (TDD):
  - the de-rotate/re-rotate round trip is exact;
  - **below the budget, the output equals full KV** (the paper says the field is lossless until it overflows);
  - merge conserves mass;
  - frame positions are monotone and stay inside the band.
- Gates:
  - KL against full KV at 8K and 32K;
  - RULER 4K–32K at or near full KV;
  - well above the streaming baseline at equal memory.

**Phase 2: orbital memory (our own design)**

- Write path: sentence units gated by surprisal (logits are already there during prefill), stored as text with the
  true position and the preceding span.
- Recall: BM25 candidates, then an attention-probe rerank. Rehydrate by re-prefilling in a second cache.
- Gates: RULER NIAH, variable tracking and QA at 64K–512K. Ablate field-only against field + recall.

**Phase 3: past 512K, depth, speed**

- RULER subset at 1M and 2M (few samples) and a long multi-turn run with flat memory.
- If it holds up, port it to llama.cpp, the paper's own integration point, which already runs Nanbeige upstream. Or
  port it to our engine.

## Compute and time [estimate]

- A Python prototype's prefill on T4 is probably 150–400 tok/s with absorb/merge overhead. A 128K sample would take
  5–15 min, and a full 65-sample RULER pass at 128K would take 6–16 GPU-hours. That is a large share of Kaggle's
  30 h/week. Above 64K, start with the 7 needle tasks + VT + 2 QA, 3 samples each.
- Phase 0–1 at 4K–32K fits in a few Kaggle sessions.

## Risks

- **Withheld parts.** Our scores may land well below the paper's. That outcome is informative, not a failure of the
  port.
- **Patent pending.** Private experiments are one thing. Check before publishing the code or shipping it in a product.
  (This is not legal advice.)
- **Unverified claims.** One author, one company, self-reported results, no code, and no independent replication yet.
- **Loop interaction and exact-recall tasks** (code, tool output). These are unknown and are the first things to
  measure.
- **Speed.** The paper's own SGF is CPU-bound between GPU steps (§10). A Python prototype will be slower still.

Related to InklingLoop: GOAL.md T0 wants ≤ 850 B/token, and a field over Inkling's 4 global layers would make that
flat. But SGF is lossy, so it would have to pass the T4 abilities gate (RULER / LongBench v2) before it could count.

## Sources

- Paper: https://arxiv.org/abs/2612.17084 (alphaXiv: https://www.alphaxiv.org/abs/2612.17084)
- Model: https://huggingface.co/Nanbeige/Nanbeige4.3-3B (config.json, modeling_nanbeige.py,
  model.safetensors.index.json), GGUF: https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF
- llama.cpp Nanbeige support: https://github.com/ggml-org/llama.cpp/pull/25994
- KVSlimmer code: https://github.com/lianjunl13-sudo/KVSlimmer · kvpress: https://github.com/NVIDIA/kvpress ·
  InfiniPot-V: https://github.com/aiha-lab/InfiniPot-V
- Nanbeige engines: https://github.com/phongndo/nanbeige-metal · https://github.com/keinebenutzer/mini_strata ·
  https://github.com/gillasg/loopscope
- Discussion: https://x.com/i/status/2132126201401544839 · https://x.com/i/status/2132010424237179251
- Related papers: https://www.alphaxiv.org/abs/2603.00907 (KVSlimmer) · https://www.alphaxiv.org/abs/2506.05410 ·
  https://www.alphaxiv.org/abs/2410.01518 (InfiniPot) · https://www.alphaxiv.org/abs/2507.14204 (LaCache) ·
  https://www.alphaxiv.org/abs/2406.13035 (D2O) · https://www.alphaxiv.org/abs/2605.31105 (GRKV) ·
  https://arxiv.org/abs/2603.14303 (SemantiCache) · https://arxiv.org/abs/2606.31145 (SeKV)
