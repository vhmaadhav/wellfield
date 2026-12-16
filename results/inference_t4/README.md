# Inference measurements on T4

## Comparison with the published experiment

Measured on Kaggle using the same RULER samples as the original [sgf_main_v1 output](../sgf_main_v1/out/sgf_orb.jsonl). Each row uses sample index 0 at that length and task. All pairs match on input SHA-256, prompt token count and reference answers. The first optimized build is [fast](fast/out) at `83373a9`. This comparison includes the one-round merge and joint rehydration already in the base branch. It measures the cumulative improvement over the published experiment.

| Length | Tasks | Prompt tok/s, published → fast | Decode tok/s, published → fast | Wall s, published → fast | Paired prefill speedup | Paired wall speedup | Score, published → fast |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | All 13 | 165.11 → 827.44 | 8.12 → 13.21 | 33.55 → 10.20 | 5.09× | 3.00× | 94.2 → 96.2 |
| 16K | 4 | 111.19 → 684.91 | 6.86 → 12.38 | 151.02 → 26.85 | 6.16× | 5.63× | 81.2 → 100 |

The 16K subset covers `niah_single_2`, `niah_multivalue`, `vt` and `qa_1`. One example per task provides a smoke check only. In particular, the published 16K score here is for those four examples, not the entire benchmark.

## How to read the measurements

- Each arm runs one sequence per GPU in FP16. The default cache parameters and decode caps stay unchanged. Scores are arithmetic means. Times and rates are medians. Each speedup is the median of the per-prompt ratios, which can differ from the ratio of the medians.
- Prefill includes body processing, sentence selection, rehydration where applicable and the question. The optimized runner includes its single tokenization pass. The original runner tokenizes once outside the timer and again inside prefill for orbital offsets.
- Wall time includes cache setup, prefill, generation and per-sample cleanup. It excludes model loading, kernel compilation at startup, RULER data preparation and queue time. Generations may differ in length. The decode rate follows the original harness convention of dividing emitted tokens by the timed generation loop, including the first token predicted by prefill.
- The reported field size is an FP16 equivalent. The peak allocator measurement includes weights, actual FP32 wells and temporary storage. The [separate INT8 test](modal/README.md) uses another provider and is excluded from the Kaggle comparisons.

## Where the factor of ten appears

A merge round is one iteration of the Ward reduction loop on one cache layer. The base branch already follows merge chains in a single round in the common case. That change reduces the count by roughly an order of magnitude relative to the published run. The model still has to compute projections, attention, retrieval and output tokens. No paired end-to-end speedup in this table reaches 10×.

Each count links to the raw sample. The round ratio divides old and new counters. Prefill and wall speedups divide old and new seconds.

| Length | Task | Published rounds | Fast rounds | Round ratio | Prefill speedup | Wall speedup |
|---|---|---:|---:|---:|---:|---:|
| 4K | niah_single_1 | [2513](../sgf_main_v1/out/sgf_orb.jsonl#L1) | [220](fast/out/sgf_orb.jsonl#L1) | 11.42× | 5.24× | 3.38× |
| 4K | niah_single_2 | [2286](../sgf_main_v1/out/sgf_orb.jsonl#L6) | [220](fast/out/sgf_orb.jsonl#L2) | 10.39× | 5.58× | 3.39× |
| 4K | niah_single_3 | [2266](../sgf_main_v1/out/sgf_orb.jsonl#L11) | [220](fast/out/sgf_orb.jsonl#L3) | 10.30× | 5.29× | 2.78× |
| 4K | niah_multikey_1 | [2235](../sgf_main_v1/out/sgf_orb.jsonl#L16) | [220](fast/out/sgf_orb.jsonl#L4) | 10.16× | 5.13× | 3.29× |
| 4K | niah_multikey_2 | [2343](../sgf_main_v1/out/sgf_orb.jsonl#L21) | [220](fast/out/sgf_orb.jsonl#L5) | 10.65× | 5.01× | 2.42× |
| 4K | niah_multikey_3 | [2409](../sgf_main_v1/out/sgf_orb.jsonl#L26) | [220](fast/out/sgf_orb.jsonl#L6) | 10.95× | 5.09× | 2.57× |
| 4K | niah_multivalue | [1772](../sgf_main_v1/out/sgf_orb.jsonl#L31) | [176](fast/out/sgf_orb.jsonl#L7) | 10.07× | 4.17× | 2.44× |
| 4K | niah_multiquery | [2254](../sgf_main_v1/out/sgf_orb.jsonl#L36) | [220](fast/out/sgf_orb_1.jsonl#L1) | 10.25× | 4.77× | 2.70× |
| 4K | vt | [2552](../sgf_main_v1/out/sgf_orb.jsonl#L41) | [220](fast/out/sgf_orb_1.jsonl#L2) | 11.60× | 5.36× | 4.12× |
| 4K | cwe | [2633](../sgf_main_v1/out/sgf_orb.jsonl#L46) | [220](fast/out/sgf_orb_1.jsonl#L3) | 11.97× | 5.66× | 3.00× |
| 4K | fwe | [2140](../sgf_main_v1/out/sgf_orb.jsonl#L51) | [220](fast/out/sgf_orb_1.jsonl#L4) | 9.73× | 4.31× | 3.24× |
| 4K | qa_1 | [888](../sgf_main_v1/out/sgf_orb.jsonl#L56) | [88](fast/out/sgf_orb_1.jsonl#L5) | 10.09× | 3.27× | 3.08× |
| 4K | qa_2 | [1847](../sgf_main_v1/out/sgf_orb.jsonl#L61) | [176](fast/out/sgf_orb_1.jsonl#L6) | 10.49× | 4.26× | 3.00× |
| 16K | niah_single_2 | [14338](../sgf_main_v1/out/sgf_orb.jsonl#L136) | [1276](fast/out/sgf_orb_2.jsonl#L1) | 11.24× | 6.21× | 5.60× |
| 16K | vt | [14901](../sgf_main_v1/out/sgf_orb.jsonl#L171) | [1276](fast/out/sgf_orb_2.jsonl#L2) | 11.68× | 6.33× | 5.87× |
| 16K | niah_multivalue | [14284](../sgf_main_v1/out/sgf_orb.jsonl#L161) | [1276](fast/out/sgf_orb_3.jsonl#L1) | 11.19× | 6.11× | 4.64× |
| 16K | qa_1 | [14473](../sgf_main_v1/out/sgf_orb.jsonl#L186) | [1276](fast/out/sgf_orb_3.jsonl#L2) | 11.34× | 5.71× | 5.65× |
