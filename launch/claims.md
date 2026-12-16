# Claims ledger

Every number in `launch/*.md` must appear here. `scripts/check_launch.sh` enforces that, and it recomputes the
headline values (C1-C14) from the raw `.jsonl` files.

Columns:
- **tokens**: the exact number strings the posts may use for this claim, separated by `;`.
- **kind**: `measured` (from a raw file), `computed` (arithmetic, must be labelled "computed" or "estimate" wherever
  it appears), `config` (a setting, not a result), `spec` (hardware or paper fact).
- **RUNS.md**: the line of `RUNS.md` that names the run. "raw only" means the run is in RUNS.md but this exact
  figure is not written there; it was recomputed from the raw file.
- Medians are over documents. Platforms are never mixed inside one row.

## Measured and computed claims

| id | claim | tokens | kind | platform | n | raw source | RUNS.md | status |
|---|---|---|---|---|---|---|---|---|
| C1 | First 1M-token run: prefill took about 44 min (median 2,642 s, 396 tok/s), fp16, one T4 | 44; 2,642; 396 | measured | Kaggle T4 | 6 docs | `results/sgf_1m_v1/out/sgf_orb.jsonl`, `sgf_orb_1.jsonl` (`prefill_s`, `prefill_tok_s`) | line 31 ("Prefill 394-404", "44 min per sample") | sourced |
| C2 | Now: 1M-token prefill on one T4 in 17 min (median wall 1,043 s; 17.4 min; 1,006 tok/s), fp16 | 17; 17.4; 1,043; 1,006 | measured | Kaggle T4 | 4 docs | `results/kaggle_1m_gaps/out/s1234_qa1_qa2.jsonl` (`wall_s`, `prefill_tok_s`) | line 21 ("1,006.2 tok/s"); wall median raw only | sourced |
| C3 | 1M-token prefill on two T4s (tensor parallel): 12.3 min (739 s wall, 1,440 tok/s), one run, dev seed | 12.3; 739; 1,440 | measured | Kaggle 2×T4 | 1 doc | `results/kaggle_1m_gaps/out/dev42_s2_tp2.jsonl` | line 21 ("739.1 s = 12.3 min/1M doc") | sourced |
| C4 | 1M-token prefill on one T4, Modal: median wall 982 s (16.4 min), 1,052 tok/s, fp16 | 982; 16.4; 1,052 | measured | Modal T4 | 17 docs (one is 961,812 tokens) | `results/modal_proof_1m_s1234/out/proof1m_sgf_*.jsonl` | line 22 ("1,027–1,129 tok/s ... ~15.6–17.2 min/doc"); median raw only | sourced |
| C5 | 32K prefill, first run: 103 tok/s (fp16, field + recall) | 103 | measured | Kaggle T4 | 50 docs | `results/sgf_main_v1/out/sgf_orb.jsonl` (length 32768) | line 34 ("165/126/112/103") | sourced |
| C6 | 32K prefill now: 855 tok/s (fp16, field + recall) | 855 | measured | Kaggle T4 | 65 docs | `results/kaggle_res1_32klb/out/r32k_sgf_orb.jsonl` | line 18 names the run; 32K tok/s raw only (the 855.7 written there is the 1M W4A16 figure, C10) | sourced |
| C7 | 32K prefill now on Modal: 1,033 tok/s (fp16) | 1,033 | measured | Modal T4 | 26 docs | `results/modal_proof_32k_s1234/out/proof32k_sgf_v2_cap4_fp16.jsonl` | line 23 ("1,033 tok/s pre") | sourced |
| C8 | Decode at 1M, first run: 7.1 tok/s (fp16) | 7.1 | measured | Kaggle T4 | 6 docs | `results/sgf_1m_v1/out/sgf_orb*.jsonl` (`decode_tok_s`) | line 31 ("decode ~7.1 tok/s") | sourced |
| C9 | Decode at 1M now: 12.5 tok/s (fp16; median 12.47; one of the 4 docs generated only a few tokens, at 8.3 tok/s) | 12.5; 12.47 | measured | Kaggle T4 | 4 docs | `results/kaggle_1m_gaps/out/s1234_qa1_qa2.jsonl` | line 21 ("12.47 tok/s decode") | sourced |
| C10 | Decode at 1M with W4A16 weights: 21.1 tok/s (mean of the 2 runs, 21.87 and 20.39), decode measured inside full 1M-token runs; both answers scored 100; prefill in that run 855.7 tok/s (slower than fp16), peak 10.9 GiB | 21; 21.1; 21.13 | measured | Kaggle T4 | 2 docs | `results/kaggle_res1_32klb/out/r1m_sgf_w4hyb.jsonl` | line 18 ("21.13 tok/s") | sourced |
| C11 | Decode at 128K now: 13.7 tok/s (fp16) | 13.7; 13.71 | measured | Kaggle T4 | 30 docs | `results/kaggle_res2_128k/out/r128k_sgf_orb.jsonl` | line 15 ("13.71 tok/s decode") | sourced |
| C12 | Resident cache 400 MiB fp16-equivalent (400.1), 934 MiB allocated (933.6), identical at 32K, 128K and 1M | 400; 400.1; 934; 933.6; 32K; 128K; 1M | measured | Kaggle T4 | 65 + 30 + 4 docs | `cache.resident_bytes`, `cache.allocated_bytes` in `r32k_sgf_orb.jsonl`, `r128k_sgf_orb.jsonl`, `s1234_qa1_qa2.jsonl` | lines 15, 18 ("400.1 MiB", "933.6 MiB") | sourced |
| C13 | Peak GPU memory at 1M: 10.3 GiB (fp16), 10.9 GiB (W4A16) | 10.3; 10.9 | measured | Kaggle T4 | 4 / 2 docs | `max_mem_alloc` in `s1234_qa1_qa2.jsonl`, `r1m_sgf_w4hyb.jsonl` | line 18 ("10.91 GiB peak"); fp16 peak raw only | sourced |
| C14 | Retrieval path (`orb_compact`) at 1M: median 13.6 s (fp16) and 10.9 s (W4A16) per question, i.e. about 11 to 14 s; wall time starts before tokenizing the in-memory 1M-token text (`generate` in `sgf/run_ruler.py`) and excludes model load; the model reads about 1.7K selected tokens, not the whole document | 11; 14; 13.6; 10.9; 1.7K | measured | Modal T4 | 24 docs each | `results/modal_proof_1m_s1234/out/proof1m_compact_v2_fp16.jsonl`, `proof1m_compact_v2_w4hyb.jsonl` (`wall_s`, `prefill_tokens`) | line 22 ("10.9 s median", "13.6 s median") | sourced |
| C15 | Needle-in-a-haystack at 1M with the field + recall: 15 of 15 docs correct across 8 RULER needle tasks, held-out seed | 15/15; 15; 8 | measured | Modal T4 | 15 docs | `results/modal_proof_1m_s1234/out/proof1m_sgf_niah_*.jsonl` (`score`) | line 22 ("8/8 NIAH = 100.0 (15/15 1M docs)") | sourced |
| C16 | Same 1M run, weaker tasks: variable tracking 20 (n=1), word frequency 0 (n=1) | 20; 0 | measured | Modal T4 | 1 + 1 docs | `proof1m_sgf_vt.jsonl`, `proof1m_sgf_fwe.jsonl` | line 22 | sourced |
| C17 | Parity (compression off, 4 short texts): our forward equals the Hugging Face reference bit-for-bit in fp32 (max logit diff 0.0); fp16 top-1 agreement 99.6% (99.56%), KL 5e-5; 4 texts × 512 tokens | 99.6%; 99.56%; 0.0; 512 | measured | Kaggle T4 | 4 texts | `results/sgf_parity_v1/out/parity.json` | line 33 | sourced |
| C18 | Full KV cache measured: 695 MiB at 4K up to 5,615 MiB at 32K (medians) | 695; 5,615; 5.5; 4K | measured | Kaggle T4 | 65 docs per length | `results/sgf_main_v1/out/full.jsonl` | line 34 ("695/1,396/2,803/5,615") | sourced |
| C19 | A plain fp16 KV cache for this model at 1M tokens would be about 176 GiB; at 128K about 22 GiB. Computed: 44 cache layers × 8 KV heads × 128 dims × 2 (K,V) × 2 bytes = 176 KiB per token (44 cache layers = 22 physical layers × 2 loops). An fp8 KV cache would be half, about 88 GiB. This formula gives 5,632 MiB at 32K, matching the measured 5,632 MiB max in C18 | 176; 22; 5,632; 88; 44 | computed | none (arithmetic from `sgf/SPEC.md`) | - | `sgf/SPEC.md` line 21-22 (model shape) | line 15 ("~22.5 GB VRAM" at 128K) | sourced |
| C20 | 1M first run vs now, one Kaggle T4: 44 min to 17 min is 2.5x | 2.5x | computed | Kaggle T4 | from C1, C2 | C1, C2 | - | sourced |
| C21 | 32K prefill first run vs now, Kaggle: 103 to 855 tok/s is 8x (8.3) | 8x; 8.3 | computed | Kaggle T4 | from C5, C6 | C5, C6 | - | sourced |
| C23 | Field only, retrieval switched off, `cosine_inv` merge option: needle found in 10 of 10 held-out docs at 32K and at 128K (`niah_single_2`) | 10 | measured | Kaggle T4 | 10 docs per length | `results/kaggle_exp5b_nb_held/out/exp5b_nb_*_lane*.jsonl` (`arms.cosine_inv_sgf_sub.score`) | line 4 ("niah_single_2 ward 0.0 → ci_sub 100.0 (10/10!)") | sourced |
| C24 | 32K RULER, 13 tasks, same 26 held-out docs: full KV 89.04, wellfield (field + recall, fp16) 90.00 | 89.04; 90.00; 26; 13 | measured | Modal T4 | 26 docs (n=2 per task) | `results/modal_proof_32k_s1234/out/proof32k_full_ref.jsonl`, `proof32k_sgf_v2_cap4_fp16.jsonl` (`score`, macro over tasks) | line 23 | sourced |
| C25 | First build's cache: 378 MiB fp16-equivalent (378.1), same 933.6 MiB allocated, at 4K to 32K and at 1M | 378; 378.1 | measured | Kaggle T4 | 65 docs per length + 6 | `cache.resident_bytes` in `results/sgf_main_v1/out/sgf_orb.jsonl`, `results/sgf_1m_v1/out/sgf_orb*.jsonl` | line 34 ("378 MB flat"), line 31 | sourced |
| C22 | Decode at 1M, Kaggle: W4A16 21.1 vs fp16 12.5 tok/s is 1.7x | 1.7x | computed | Kaggle T4 | from C9, C10 | C9, C10 | - | sourced |

## Config and spec numbers (not results)

| token | kind | what it is | source |
|---|---|---|---|
| 1,048,576 | config | the 1M benchmark length (2^20 tokens) | `length` field in every 1M `.jsonl` |
| 512 | config | recent-window tokens kept exact (`W=512`) | `README.md` run command (`"W": 512`) |
| 1,024 | config | gist wells (centroids) per layer and KV head (`G=1024`) | `README.md` line 12 |
| 3B | spec | model size class (Nanbeige4.3-3B, about 3B parameters) | model name |
| 4 | config | 4-bit weights (W4A16) | `sgf/quant.py`, C10 |
| 16 | spec | T4 has 16 GB of memory | NVIDIA T4 spec page linked in `reports/inference.md` line 24 |
| 2612.17084 | spec | arXiv id of the SGF paper | `README.md` line 4 |
| 2 | config | Kaggle's free tier gives two T4s; also n=2 docs in C10 | Kaggle T4×2 runs in RUNS.md |
| 280 | spec | X character limit per post | X |
| 23 | spec | X counts every link as 23 characters | X |
| 1,200; 1,800; 3 | spec | LinkedIn length target and hashtag limit from the brief | brief |
| 6; 7; 8; 9; 1; 5 | config | post numbering, list numbering and counts in the drafts (not measurements) | drafts |
| 8; 10 | config | posting window 8 to 10 am ET (judgment, not data) | `launch/launch_plan.md` |
| 400 × 300; 1200 × 900; 4; 45; 180; 0; 50; 100; 150; 25; 250; 1,000 | config | chart canvas, rounding, hatch angle and axis ticks | `launch/charts/make_charts.py` |
| 26.6; 35.2 | measured | colour-blind check of the chart palette (CVD and normal-vision ΔE) | `dataviz` skill `validate_palette.js`, run on `#257de0,#f47230` |
| 11; 12 | config | paper sections that state the patent status (§1, §11) | `reports/SGF on Nanbeige4.3-3B feasibility.md` line 16 |
| 2023; 2024; 2025; 2026 | spec | calendar years of the examples in `launch/research.md` | linked pages |

## Third-party numbers (research notes only, never in our posts)

| token | what | source |
|---|---|---|
| 24x; 3.5x | vLLM launch: throughput vs HF Transformers and vs TGI | https://vllm.ai/blog/2023-06-20-vllm |
| 330; 70 | KVPress blog: GB of KV cache for 1M tokens on a 70-billion-parameter Llama 3, fp16 | https://huggingface.co/blog/nvidia/kvpress |
| 4 million; 22.2x | StreamingLLM project page: tokens stable, speedup vs sliding-window recomputation | https://hanlab.mit.edu/projects/streamingllm |
| 421; 65 | StreamingLLM HN thread: points, comments | https://news.ycombinator.com/item?id=37740932 |
| 364; 164 | llama.cpp HN thread: points, comments | https://news.ycombinator.com/item?id=49267928 |
| 80%; 50%; 0% | Unsloth Show HN title: faster, less memory, accuracy loss | https://news.ycombinator.com/item?id=38487199 |
| 76 | KVPress blog upvotes | https://huggingface.co/blog/nvidia/kvpress |

## Numbers in the brief that were changed or withheld

- "About 16 min now" mixed Kaggle (1,043 s = 17.4 min) and Modal (982 s = 16.4 min). The posts say **17 min on one
  free Kaggle T4**, because "free" means Kaggle (Modal is paid) and the 44-minute first run was also Kaggle. Modal's
  982 s is kept for replies, labelled Modal.
- "855 tok/s at 32K (Kaggle)" is correct (C6, n=65), but RUNS.md writes 855.7 tok/s for a different thing (1M
  prefill with W4A16 weights, C10). The coincidence is recorded here so nobody cites the wrong row.
- "Decode about 7 to about 13.7 tok/s fp16": 7.1 is a 1M figure (C8) and 13.7 is a 128K figure (C11). For a
  like-for-like claim the posts use 1M on both sides: **7.1 to 12.5 tok/s fp16, 21.1 with W4A16** (all Kaggle).
  13.7 at 128K stays available for replies.
- "Cache flat from 4K to 1M": the current config (400.1 MiB) is measured on Kaggle at 32K, 128K and 1M, and on
  Colab from 4.1K tokens up. The first config (378.1 MiB) is measured on Kaggle at 4K, 8K, 16K, 32K and 1M. The posts
  say "the same 400 MiB at 32K, 128K and 1M" so every point is one platform and one config.
- "1M in 20 minutes": no notebook exists yet and none has been timed on a T4. Posts do not promise a time-to-first-answer.
