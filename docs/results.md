# Results

Every number here is a median over documents, computed from the raw `.jsonl` files in `results/`. Each claim names
its platform and `n`. Kaggle and Modal numbers are never combined in one claim; "free T4" always means Kaggle.
The full claims ledger, with the raw file behind each number, is [`launch/claims.md`](../launch/claims.md);
`bash scripts/check_launch.sh` recomputes the headline figures. The run ledger is [`RUNS.md`](../RUNS.md).

Model: Nanbeige4.3-3B. Config: 1,024 gist wells per layer and KV head, a 512-token exact window, field + recall
(`sgf_orb`) unless stated.

## Memory: the cache does not grow

![KV cache memory by context length](../launch/charts/cache_flat.png)

| context | wellfield cache (fp16-equivalent / allocated) | full fp16 KV cache | n |
|---|---|---|---|
| 32K | 400 MiB / 934 MiB | 5.5 GiB, measured | 65 |
| 128K | 400 MiB / 934 MiB | about 22 GiB, computed, not run | 30 |
| 1M | 400 MiB / 934 MiB | about 176 GiB, computed, not run | 4 |

Kaggle T4. The full-KV size is computed as 44 cache layers (22 layers × 2 loops) × 8 KV heads × 128 dims × 2 (K, V)
× 2 bytes = 176 KiB per token; that formula reproduces the 5.5 GiB measured at 32K. Peak GPU memory at 1M tokens is
10.3 GiB in fp16 (n=4) and 10.9 GiB with 4-bit weights (n=2).

## Reading speed (prefill)

![Time to read a 1M-token document](../launch/charts/prefill.png)

| what | first build | now | n (first / now) |
|---|---|---|---|
| 1M-token document, one Kaggle T4 | 44 min | 17.4 min (1,006 tok/s) | 6 / 4 |
| 1M-token document, two Kaggle T4s (tensor parallel) | n/a | 12.3 min (1,440 tok/s) | 1 run, dev seed |
| 32K-token document, one Kaggle T4 | 103 tok/s | 855 tok/s | 50 / 65 |

Modal T4, for reference and never mixed with the rows above: 1M in 982 s (16.4 min, n=17), 32K at 1,033 tok/s
(n=26). The first 1M build already used the one-round merge but kept the older 378 MiB configuration.

## Answer speed (decode)

![Decode speed with a 1M-token context](../launch/charts/decode.png)

| with a 1M-token context, Kaggle T4 | tok/s | n |
|---|---|---|
| first build, fp16 | 7.1 | 6 |
| now, fp16 | 12.5 | 4 |
| now, 4-bit weights (W4A16) | 21.1 | 2 (both answers correct) |

At 128K the fp16 decode median is 13.7 tok/s (n=30, Kaggle). Every new token attends to the same fixed-size cache,
so decode cost does not grow with the document.

## Quality

RULER, held-out seed 1234. Scores are task-macro averages (0 to 100).

| setting | platform | full KV | wellfield (field + recall) | BM25 retrieval | field only | recent window only | n per task |
|---|---|---|---|---|---|---|---|
| 32K, 13 tasks | Kaggle | not run | 88.03 | 81.13 | 29.05 | 16.28 | 5 |
| 32K, 13 tasks | Modal | 89.04 | 90.00 | not run | not run | not run | 2 |
| 128K, 6 tasks | Kaggle | does not fit a T4 | 74.44 | 64.22 | 30.67 | 23.00 | 5 |

At 32K on the same 26 Modal documents, full KV and wellfield are a tie within noise (n=2 per task). At 128K, per
task: wellfield is ahead on variable tracking (100 vs 52) and word frequency (86.7 vs 53.3); retrieval is ahead on
narrative QA (`qa_2`, 80 vs 60); both score 0 on common-word counting (`cwe`).

At 1M tokens (Modal T4, field + recall): needle-in-a-haystack 15 of 15 documents across 8 RULER needle tasks.
Weak spots in the same run: variable tracking 20 and word frequency 0, one document each.

Field only, retrieval switched off, with the opt-in `cosine_inv` merge: the needle task `niah_single_2` goes from 0
(default Ward merge) to 10 of 10 held-out documents at both 32K and 128K (Kaggle T4). Field-only at 1M is not
measured.

## Parity

With compression off, our forward pass equals the Hugging Face reference bit-for-bit in fp32 and agrees on the
top-1 token 99.6% of the time in fp16 (KL 5e-5), on 4 texts of 512 tokens (`results/sgf_parity_v1`).

## Limits of these results

- Small samples: n is 1 to 65 depending on the row, and is stated everywhere.
- 3B models only (Nanbeige4.3-3B; Qwen2.5-3B for the mechanism checks).
- T4 GPUs only. These are not comparisons with optimised serving engines such as llama.cpp or vLLM.
- Counting and broad aggregation over a whole document are weak spots for a fixed-size cache.
