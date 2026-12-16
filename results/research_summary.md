# Research Summary: Fixed-Memory SGF-Style Cache — Benchmark Audit, Baselines & Outlier-Protected Angular Merging (`cosine_inv`)

**Branch:** `research/baselines-and-mechanisms` (PR #2; default inference path unchanged; all new mechanisms behind CLI flags)  
**Models:** `Nanbeige/Nanbeige4.3-3B` (FP16; 40Q / 8KV, 32 cache layers, `head_dim=128`) and `Qwen/Qwen2.5-3B-Instruct` (FP16 via `sgf/hf_adapter.py`; 16Q / 2KV, 36 layers, `head_dim=128`; real-weights no-eviction parity gate `top1_agree = 1.000`, `KL = 7e-7`)  
**Hardware:** Free Tesla T4 (14.6 GiB VRAM) on Kaggle T4×2 and Google Colab T4 (per user approval; zero Modal spend for this study).  
**Reproducibility:** Run `python3 tools/verify_mechanisms.py` to recompute every Exp 1–5 table directly from raw `.jsonl` logs.  
**Terminology & Provenance Note:** This repository implements an **SGF-style** fixed-memory cache inspired by Siemens' arXiv 2612.17084 (which discloses patent-pending status in §§1 & 11) with our own BM25 orbital recall and `cosine_inv` merge geometry. All numbers below are **measured** from raw `.jsonl` files (paths linked) unless explicitly marked as estimates.

---

## 1. Executive Answer & Headline Result

**Two questions answered on strictly held-out data (`seed=1234`, `n=5–10`) across two model families (`Nanbeige4.3-3B` and `Qwen2.5-3B-Instruct`) at 32K, 128K, and 1M tokens:**

1. **Benchmark Audit — Why Standard Ward Compression Looks Better on Synthetic RULER Than on Real Prose (Exps 1–3):**
   - **Zipf prefix/window leakage on `fwe` / `cwe` (Exp 1, `n=10`):** With *no compressed field at all*, feeding only the 88-token prompt anchor (`anchor_88`) scores **80.0** on 32K `fwe` (`100%` target coverage), and feeding only the last 512 tokens (`window_512`) scores **93.3** on `fwe` (`100%` coverage at 32K & 128K) and **20.0** on `cwe`. By contrast, `vt` has **0.0%** anchor coverage and **0.0% (32K) / 4.0% (128K)** window coverage.
   - **Repeating-filler artifact on RULER `vt` (Exps 2 & 3, `n=10` across both models):** Standard RULER `vt` repeats `"The grass is green. The sky is blue..."` ~1,500×. Because identical filler copies have near-zero key distance, Ward collapses filler into a few high-mass wells and leaves **91.8% (32K) / 91.0% (128K)** of `VAR` tokens in unmerged `mass=1` wells (`sgf` field-only = **90.0** @32K and **72.0** @128K on Nanbeige; **62.0** @32K on Qwen2.5-3B). Swapping **only** the filler to diverse Paul Graham prose (`vt_essay`, identical `VAR` chains) collapses `var_rep_frac(m==1)` from **91.8% → 11.4%** (32K) and **91.0% → 12.4%** (128K) and lowers pure field-only `sgf` from **90.0 → 0.0** (Nanbeige 32K), **72.0 → 8.0** (Nanbeige 128K), and **62.0 → 8.0** (Qwen2.5-3B 32K), dropping `sgf_orb_cap4` **below plain BM25 RAG** (`28.0 vs 40.0` @32K, `30.0 vs 46.0` @128K on Nanbeige; `62.0 vs 84.0` on Qwen).

2. **First-Principles Algorithmic Result — Outlier-Protected Angular Merging (`cosine_inv`) + Parameter-Free Sublinear Bias (Exps 4, 4b, 5a, 5b):**
   - **Root cause:** Ward's harmonic mass factor $\frac{m_i m_j}{m_i + m_j}\|k_i - k_j\|^2$ is **biased against rare outliers** on high-entropy prose: merging a rare `mass=1` fact into an `m=50` prose cluster (`cost = 0.98 d²`) is **25× cheaper** than merging two `m=50` prose clusters (`cost = 25 d²`).
   - **Fix (`--merge-metric cosine_inv --bias-mode sublinear`, zero extra memory, zero extra compute, zero hand-tuned parameters):** Pass unit-normalized keys $\hat{k}_i = k_i / \|k_i\|_2$ and inverse masses $\tilde{m}_i = 1000 / m_i$ into the exact same 65 TFLOP/s FP16 Tensor Core partner-selection kernel so dense prose clusters merge with *each other* while rare `mass=1` facts survive unmerged (`frac(m==1): 0.07–0.11 → 0.97–0.99`; `var_rep_frac(m==1): 11.4% → 99.7%` at 32K, `12.6% → 100.0%` at 128K), paired with parameter-free `log(1 + log(m))` attention bias so the giant prose sink (`max_mass ≈ 25K–112K`) cannot drown pure `mass=1` wells.
   - **Strictly held-out confirmation (`seed=1234`, `n=10`, tuned ONLY on dev `seed=42`, no retrieval — pure field-only `sgf`):**
     - **`Nanbeige4.3-3B` @ 32K (`411.1 MiB` res, `884 tok/s`, 6 tasks):** **`ward_sgf 25.3 → cosine_inv_sgf_sub 68.4 (+43.1 pts; vs pure BM25 RAG 57.7, +10.7, with no retrieval)`** — `niah_single_2` **0.0 → 100.0 (10/10)**, `vt_essay` **0.0 → 80.0 (2× RAG 40.0)**, `niah_multivalue` **5.0 → 72.5 (`75.0` wcap4)**, `vt` **90.0 → 96.0**, `cwe` **37.0 → 42.0 (vs RAG 0.0)**.
     - **`Nanbeige4.3-3B` @ 128K (128× compression into `G=1024`, `411.1 MiB` vs `22.5 GB` Full-KV, `884 tok/s`):** `niah_single_2` **0.0 → 100.0 (10/10)**, `vt_essay` **8.0 → 54.0 (+46.0; vs pure BM25 RAG 46.0 and `masked` 26.0, with no retrieval)**.
     - **`Qwen2.5-3B-Instruct` @ 32K (`84.1 MiB` res, `2,233 tok/s`, 7 tasks):** **`ward_sgf 22.5 → cosine_inv_sgf_sub 45.9 (+23.4, 2.04×)`** — `niah_single_2` **30.0 → 100.0 (10/10)**, `vt_essay` **8.0 → 56.0 (7×)**, `niah_multivalue` **2.5 → 50.0 (20×)**, `cwe` **15.0 → 21.0 (vs `masked` 3.0 / `rag` 0.0)**; and with orbital recall, `cosine_inv_orb_sub` (**63.0**) vs `ward_orb_cap4` (**60.6**, `+2.4`), reaching **100.0 (10/10)** on `niah_multivalue`.

3. **Full Multi-Arm Baselines & Boundaries (Steps 1–3):**
   - At 32K (`n=5`, all 13 RULER tasks, Nanbeige4.3-3B), `sgf_orb` (`G=2048 + recall_sublinear`) scores **89.36** vs `sgf_orb` (`G=1024 + cap=4`) **88.03**, pure `rag` **81.13** (`+8.23`), and Full-KV ref **89.04** (`n=2`), while on `LongBench test` (`n=10`/task) it doubles `passage_count` (`10.0% → 20.0%` vs `rag 0.0%`).
   - **Boundaries:** Multi-sentence narrative QA (`qa_1`, `qa_2`) still requires retrieval (`10–20` field-only vs `40–80` with recall); on Nanbeige `vt_essay`, turning BM25 recall *on* atop `cosine_inv` actually *hurts* (`80.0 → 24.0` @32K, `54.0 → 10.0` @128K) because BM25 pulls distractor/1-shot variable chains into the recalled pool; and uniform-frequency 128K `cwe` remains a capacity cliff.

---

## 2. Controlled Multi-Arm Baselines (Steps 1 & 2)

> **Memory reporting transparency:** `resident` reports fp16-equivalent KV slots (`SGFField.stats()["resident_bytes"]`, comparable to Full-KV). Because `SGFField` stores well centroids/positions in `fp32` plus preallocated merge/attention scratch, actual GPU buffer allocation (`allocated_bytes`) is ~2.3× (`G=1024`) to ~2.85× (`G=2048`) higher. All three columns (`resident`, `allocated`, `peak VRAM`) are reported side by side.

### 2.1 RULER at 32K (`L = 32,768`, held-out `seed=1234`, `n=5` = 65 docs/arm, all 13 tasks)

Measured from [results/kaggle_res1_32klb/out](file://~/Documents/Development/sgf-nanbeige/results/kaggle_res1_32klb/out) (`r32k_*.jsonl`, 0 errors), [results/colab_step3_heldout/out/ho_g2048_recsub_r32k.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_step3_heldout/out/ho_g2048_recsub_r32k.jsonl) (0 errors), and the previously measured Full-KV reference [results/modal_proof_32k_s1234/out/proof32k_full_ref.jsonl](file://~/Documents/Development/sgf-nanbeige/results/modal_proof_32k_s1234/out/proof32k_full_ref.jsonl) (`n=2`, 26 docs).

| Task (`L=32,768`, `seed=1234`) | `sgf_orb` (`G=2048 + rec_sub`, **new**) | `sgf_orb` (`G=1024 + cap=4`) | `rag` (pure BM25) | `sgf` (field only) | `stream` (window only) | *Full-KV ref (`n=2`)* |
|---|---:|---:|---:|---:|---:|---:|
| `niah_single_1` | **100.0** | **100.0** | **100.0** | **100.0** | 0.0 | *100.0* |
| `niah_single_2` | **100.0** | **100.0** | **100.0** | 0.0 | 0.0 | *100.0* |
| `niah_single_3` | **100.0** | **100.0** | **100.0** | 0.0 | 0.0 | *100.0* |
| `niah_multikey_1` | **100.0** | **100.0** | **100.0** | 0.0 | 0.0 | *50.0* |
| `niah_multikey_2` | **100.0** | **100.0** | **100.0** | 0.0 | 0.0 | *100.0* |
| `niah_multikey_3` | **100.0** | **100.0** | **100.0** | 0.0 | 0.0 | *100.0* |
| `niah_multivalue` | 95.0 | 95.0 | **100.0** | 0.0 | 10.0 | *87.5* |
| `niah_multiquery` | **100.0** | **100.0** | **100.0** | 5.0 | 5.0 | *75.0* |
| **`vt` (multi-hop)** | **100.0** | 96.0 | 28.0 | **88.0** | 8.0 | *100.0* |
| **`cwe` (common words)** | **40.0** | **40.0** | 0.0 | 38.0 | 22.0 | *95.0* |
| **`fwe` (freq words)** | **86.7** | 73.3 | **86.7** | **86.7** | 66.7 | *100.0* |
| `qa_1` (SQuAD) | 80.0 | 80.0 | 80.0 | 20.0 | 40.0 | *100.0* |
| `qa_2` (HotpotQA) | 60.0 | 60.0 | 60.0 | 40.0 | 60.0 | *50.0* |
| **13-Task Macro Avg** | **89.36** | **88.03** | **81.13** | **29.05** | **16.28** | ***89.04*** |
| **Δ vs pure `rag`** | **+8.23** | **+6.90** | 0.00 | -52.08 | -64.85 | *+7.91* |
| Median Wall / Doc | 58.84 s | 45.46 s | **10.53 s** | 49.25 s | 49.28 s | *66.95 s (2×T4)* |
| Median Prefill / Decode | 647.8 / 8.25 tok/s | 855.1 / 11.06 tok/s | 736.6 / 11.04 tok/s | 869.6 / 10.56 tok/s | 871.9 / 10.40 tok/s | *622 / 7.60 tok/s* |
| `resident` (fp16-eq) | 576.1 MiB | 400.1 MiB | **65.3 MiB** | 378.1 MiB | 312.1 MiB | *5,632 MiB* |
| `allocated` (GPU) | 1,643.1 MiB | 933.6 MiB | **66.9 MiB** | 933.6 MiB | 312.1 MiB | — |
| Peak VRAM (`max_mem_alloc`) | 10.86 GiB | 10.40 GiB | **8.22 GiB** | 9.07 GiB | 8.50 GiB | *2×T4* |

### 2.2 RULER at 128K (`L = 131,072`, held-out `seed=1234`, `n=5` = 30 docs/arm, 6 tasks)

Measured from [results/kaggle_res2_128k/out](file://~/Documents/Development/sgf-nanbeige/results/kaggle_res2_128k/out) (`r128k_*.jsonl`, 120 docs total, 0 errors). Full-KV requires ~22.5 GB KV cache alone and cannot run on a single 15 GB T4.

| Task (`L=131,072`, `seed=1234`, `n=5`) | `sgf_orb` (`G=1024 + cap=4`) | `rag` (pure BM25) | `sgf_orb - rag` | `sgf` (field only) | `stream` (window only) |
|---|---:|---:|---:|---:|---:|
| `niah_single_2` | **100.0** | **100.0** | `0.0` | 0.0 | 0.0 |
| `niah_multivalue` | **100.0** | **100.0** | `0.0` | 0.0 | 0.0 |
| **`vt` (multi-hop)** | **100.0** | 52.0 | **+48.0** | **60.0** *(above RAG)* | 0.0 |
| **`fwe` (freq words)** | **86.7** | 53.3 | **+33.3** | 80.0 | 80.0 |
| `qa_2` (2-hop QA) | 60.0 | **80.0** | **-20.0** | 40.0 | 40.0 |
| `cwe` (common words) | 0.0 | 0.0 | `0.0` | 4.0 | **18.0** |
| **6-Task Macro Avg** | **74.44** | **64.22** | **+10.22** | **30.67** | **23.00** |
| Median Wall / Doc | 133.92 s | **4.57 s** | — | 149.90 s | 152.18 s |
| Median Prefill / Decode | 1,008.5 / 13.71 tok/s | 336.0 / 16.47 tok/s | — | 895.9 / 12.48 tok/s | 904.2 / 10.48 tok/s |
| `resident` / `allocated` / Peak | 400.1 / 933.6 MiB / 10.74 GiB | 44.3 / 50.0 MiB / 8.19 GiB | — | 378.1 / 933.6 MiB / 9.05 GiB | 312.1 / 312.1 MiB / 8.50 GiB |

### 2.3 Public Whole-Document Benchmark: LongBench `test` (`n=10`/task = 20 docs/arm)

Dataset: `THUDM/LongBench` (`data.zip`), pinned HF commit `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`, **MIT License** (THU-KEG & Zhipu AI). Disjoint `dev` (indices 0–9) and `test` (indices 50–59) splits. Official metrics: `count_score` (`passage_count`, 9.6K–24.8K tokens) and exact LCS `rouge_l_f1` (`gov_report`, 5.8K–15.6K tokens). Measured from [results/colab_lb_test_4arm/out](file://~/Documents/Development/sgf-nanbeige/results/colab_lb_test_4arm/out) and [results/colab_step3_heldout/out/ho_g2048_recsub_lb.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_step3_heldout/out/ho_g2048_recsub_lb.jsonl) (0 errors).

| Arm (`LongBench test`, `n=10`/task) | `gov_report` (ROUGE-L) | `passage_count` (Exact) | Overall | Med Wall | `resident` (fp16-eq) | `allocated` (GPU) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sgf_orb` (`G=2048 + rec_sub`, new)** | 13.65 | **20.00** | **16.82** | 39.4 s | 576.1 MiB | 1,643.1 MiB | 10.18 GiB |
| **`sgf_orb` (`G=1024 + cap=4`)** | 13.43 | 10.00 | 11.72 | 24.7 s | 400.1 MiB | 933.6 MiB | 9.46 GiB |
| **`rag` (pure BM25)** | 12.92 | 0.00 | 6.46 | **9.3 s** | **64.0 MiB** | **66.5 MiB** | **7.96 GiB** |
| **`sgf` (field only)** | 14.24 | 0.00 | 7.12 | 24.4 s | 400.1 MiB | 933.6 MiB | 8.82 GiB |
| **`stream` (window only)** | **14.70** | 0.00 | 7.35 | 28.7 s | 312.1 MiB | 312.1 MiB | 8.50 GiB |

### 2.4 Real 1M-Token (`L = 1,048,576`) SGF Measurements on Kaggle T4

Measured from [results/kaggle_1m_gaps/out](file://~/Documents/Development/sgf-nanbeige/results/kaggle_1m_gaps/out) and [results/kaggle_res1_32klb/out/r1m_sgf_w4hyb.jsonl](file://~/Documents/Development/sgf-nanbeige/results/kaggle_res1_32klb/out/r1m_sgf_w4hyb.jsonl) (supplementing [results/modal_proof_1m_s1234/out](file://~/Documents/Development/sgf-nanbeige/results/modal_proof_1m_s1234/out)):

| 1M SGF Run (Kaggle T4, `L = 1,048,576`) | Scope | Score | Prefill tok/s | Decode tok/s | `resident` / `allocated` / Peak | Raw File |
|---|---|---:|---:|---:|---|---|
| **`r1m_sgf_w4hyb` (real 1M W4A16-Hybrid decode)** | `niah_single_2`, `niah_multivalue` (`n=1`, `s1234`) | **100.0 (2/2)** | 855.7 | **21.13** *(3.0× baseline 7.13)* | 400.1 / 933.6 MiB / 10.91 GiB | [r1m_sgf_w4hyb.jsonl](file://~/Documents/Development/sgf-nanbeige/results/kaggle_res1_32klb/out/r1m_sgf_w4hyb.jsonl) |
| **`s1234_qa1_qa2` (FP16 full 1M field)** | `qa_1` (2/2), `qa_2` (1/2) (`n=2`, `s1234`) | **75.0** (`100` / `50`) | 1,006.2 | 12.47 | 400.1 / 933.6 MiB / 10.4 GiB | [s1234_qa1_qa2.jsonl](file://~/Documents/Development/sgf-nanbeige/results/kaggle_1m_gaps/out/s1234_qa1_qa2.jsonl) |
| **`dev42_s2_tp2` (2×T4 TP2 1M prefill)** | `niah_single_2` (`n=1`, `s42`) | **100.0** | **1,440.4** *(12.3 min/doc)* | 11.26 | 400.1 MiB / 5.35 GiB/GPU | [dev42_s2_tp2.jsonl](file://~/Documents/Development/sgf-nanbeige/results/kaggle_1m_gaps/out/dev42_s2_tp2.jsonl) |
| **`dev42_vt_anc600` (`--anchor-len 600`)** | `vt` (`n=1`, `s42`) | **100.0** *(vs 20.0 @ A=64)* | 863.9 | 11.13 | 499.1 MiB | [dev42_vt_anc600.jsonl](file://~/Documents/Development/sgf-nanbeige/results/kaggle_1m_gaps/out/dev42_vt_anc600.jsonl) |
| **`dev42_fwe_wcap16` (`--well-mass-cap 16`)** | `fwe` (`n=1`, `s42`) | **0.0** *(negative result)* | 936.8 | 11.96 | 400.1 MiB | [dev42_fwe_wcap16.jsonl](file://~/Documents/Development/sgf-nanbeige/results/kaggle_1m_gaps/out/dev42_fwe_wcap16.jsonl) |

Combined with the 17 completed 1M docs in `modal_proof_1m_s1234`, full-field 1M `sgf_orb` on held-out `seed=1234` now covers **all 12/12 feasible 1M tasks** (21 docs: 8/8 NIAH = 100.0, `qa_1` = 100.0, `qa_2` = 50.0, `vt` = 20.0 at `A=64`, `fwe` = 0.0 → **80.83 macro / 85.7 micro**). Note that the earlier `27.02 tok/s` figure was kernel-profile-only (`T=512/T=1`), whereas real end-to-end 1M W4A16-Hybrid decode measures **21.13 tok/s** (`21.87` / `20.39`).

---

## 3. Step 3: Principled Aggregation & Bias Ablations (Dev `seed=42` & LongBench `dev`)

All 8 configurations were evaluated on identical **dev** samples: RULER 32K (`seed=42`, `n=5`, `cwe, fwe, niah_multivalue, vt` = 20 docs) and LongBench `dev` (`n=10`/task = 20 docs), strictly separated from held-out `seed=1234` / LongBench `test`. Raw outputs: [colab_step3_dev_a](file://~/Documents/Development/sgf-nanbeige/results/colab_step3_dev_a), [colab_step3_dev_b](file://~/Documents/Development/sgf-nanbeige/results/colab_step3_dev_b), [colab_step3_dev_c](file://~/Documents/Development/sgf-nanbeige/results/colab_step3_dev_c).

| Dev Config (`seed=42` / LB `dev`) | `cwe` | `fwe` | `mv` | `vt` | RULER Avg | LB `gov_report` | LB `passage_cnt` | `res` / `alloc` MiB | Prefill tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` (`A=64, G=1024, cap=4`) | **40.0** | 86.7 | **100.0** | 96.0 | 80.67 | 14.41 | 0.0 | 400 / 934 | 868.0 |
| `--bias-mode centered` (no cap) | 22.0 | 80.0 | 100.0 | 76.0 | 69.50 | 14.40 | 0.0 | 400 / 934 | 863.1 |
| `--bias-mode sublinear` (no cap) | 26.0 | 80.0 | 100.0 | **100.0** | 76.50 | 14.13 | 0.0 | 400 / 934 | 864.1 |
| `--coherence-alpha 1.5` (`cap=4`) | 34.0 | 86.7 | 100.0 | 96.0 | 79.17 | **14.63** | 0.0 | 400 / 936 | 785.6 |
| `--freq-merge-power 1.5` (`cap=4`) | 18.0 | 80.0 | 100.0 | 92.0 | 72.50 | 13.96 | 0.0 | 400 / 934 | 799.3 |
| **`--G 2048` (`A=64, cap=4`)** | 38.0 | 86.7 | **100.0** | **100.0** | **81.17** | 14.31 | **20.0** | 576 / 1,643 | 673.2 |
| `A=1024, G=1024, recall_sublinear` | 0.0 | **93.3** | **100.0** | **100.0** | 73.33 | *(14 err)* | *(14 err)* | 572 / 1,106 | 869.9 |
| `A=1024, G=2048, recall_sublinear` | 0.0 | **93.3** | 90.0 | **100.0** | 70.83 | *(17 err)* | *(17 err)* | 748 / 1,815 | 729.9 |

### Mechanistic Findings from Prediction Audits
1. **Why `--freq-merge-power 1.5` failed (`cwe` 40 → 18):** Penalizing merges on high-mass wells (`cost *= max(m_i, m_j)^0.5`) forces merges onto small wells while preserving early garbage dumps, preventing repeated-word occurrences from coalescing into pure clusters. This is consistent with the synthetic well-purity probe on real Nanbeige keys.
2. **Why `--bias-mode centered` failed (`cwe` 40 → 22, `vt` 96 → 76):** Subtracting `log(mean(m))` (~`-3.4` at 32K) shifts all compressed wells downward relative to the unmerged `W=512` recent window (bias `0`). Reading the predictions confirmed the model stopped attending to the 32K field and counted only the last 512 tokens (reporting counts of 2–4 and citing entry indices `4351–4407`).
3. **Why global `--bias-mode sublinear` split lookup vs aggregation (`vt` 96 → 100, `cwe` 40 → 26):** Parameter-free `log(1+log(m))` bounds well bias smoothly (`O(log log L)`) without a hand-set mass cap, raising `vt` — but attenuates `log(m)` frequency contrast when no recall is active (`r == 0`). This motivated **`--bias-mode recall_sublinear`** (`sgf/caches.py`), which applies `log(1+log(m))` *only* when `r > 0` and preserves exact `log(m)` when `r == 0`.
4. **Why `--anchor-len 1024` unexpectedly collapsed `cwe` (`40 → 0`) while boosting `fwe` (`86.7 → 93.3`):** `cwe` prompts begin with an ~850-token 1-shot example. Keeping that 1-shot example in sharp, unmerged anchor KV tokens overpowered the compressed 32K wells, causing the model to literally copy the 1-shot example's common words (`today`, `bowl`, `heavy`, citing items `9, 10, 15, 60, 81, 86`).
5. **Bug caught & fixed during mandatory audit (`fc60150`):** `sgf/orbital.py` `rehydrate()` crashed with `ValueError: torch.cat(): expected a non-empty list of Tensors` whenever all BM25-selected spans fell inside `[0, anchor_len)` (exposed on 14 LongBench docs at `A=1024`). Fixed to return `(None, None)` cleanly and regression-tested (`42 passed, 1 skipped` on T4).

### Held-Out Confirmation (`seed=1234` & LongBench `test`)
Locking the dev winner (**`A=64, G=2048` + parameter-free `--bias-mode recall_sublinear`**, zero hand-set cap) and evaluating once on held-out `seed=1234` ([results/colab_step3_heldout](file://~/Documents/Development/sgf-nanbeige/results/colab_step3_heldout), 0 errors, 85 docs):
- **32K RULER (`n=5`, all 13 tasks):** **`88.03 → 89.36 (+1.33)`** with **0 task regressions** (`vt` 96.0 → **100.0**, `fwe` 73.3 → **86.7**, all 8 NIAH **99.38%** without `--recall-mass-cap`), widening the lead over pure RAG (`81.13`) to **`+8.23`**.
- **LongBench `test` (`n=10`/task):** **`11.72 → 16.82 (+5.11)`**, doubling exact `passage_count` (**10.0% → 20.0%**) and improving `gov_report` (**13.43 → 13.65**), above `rag` (`6.46`), `sgf` (`7.12`), and `stream` (`7.35`).

---

## 4. Mechanistic Benchmark Audit (Exps 1–3, Held-Out `seed=1234`, `n=10`)

Before claiming any fixed-memory win on RULER, we ran three causal diagnostic experiments (`sgf/mechanisms.py`, verified via `python3 tools/verify_mechanisms.py`).

### 4.1 Exp 1: No-Document & Prefix/Window Leakage Controls (`Nanbeige4.3-3B`, `n=10`)
Measured from [results/colab_exp1_nodoc/out/exp1_nodoc_cov.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_exp1_nodoc/out/exp1_nodoc_cov.jsonl) (0 errors):

| Task | `L` | `no_doc` | `anchor_88` | `window_512` | Ref in `anchor_88` | Ref in `window_512` | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| `fwe` | 32K | 0.0 | **80.0** | **93.3** | 100.0% | 100.0% | **Zipf prefix/window artifact** — top-3 frequent tokens appear in both anchor and tail window |
| `fwe` | 128K | — | — | — | 70.0% | 100.0% | Same Zipf head-concentration at 128K |
| `cwe` | 32K | 1.0 | 0.0 | **20.0** | 1.0% | 61.0% | Window alone earns ~20 pts at 32K (`window_cov=61%`), dropping to `20%` cov at 128K |
| `vt` | 32K / 128K | — | — | — | **0.0%** | **0.0% / 4.0%** | **Zero prefix/window leakage** — genuine long-range memory test |

### 4.2 Exps 2 & 3: The Repeating-Filler Artifact on RULER `vt` Across Two Model Families (`n=10`)
Standard RULER `vt` pads the haystack with ~1,500 identical copies of `"The grass is green. The sky is blue..."`. We built `vt_essay` (`sgf/mechanisms.py::make_vt_essay`), which keeps the **exact same 5-hop `VAR` chain, prompt, and token length** while replacing **only** the repeating filler sentences with diverse Paul Graham essay prose. Measured from [results/kaggle_exp2_vtmech/out](file://~/Documents/Development/sgf-nanbeige/results/kaggle_exp2_vtmech/out) (Nanbeige4.3-3B, 32K & 128K, `n=10`, 0 errors) and [results/colab_exp3_qwen25/out/exp3_qwen25_32k.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_exp3_qwen25/out/exp3_qwen25_32k.jsonl) (Qwen2.5-3B-Instruct, 32K, `n=10`, 0 errors):

| Model & Length (`G=1024`, `n=10`) | Haystack | `sgf` *(field-only)* | `sgf_orb_cap4` | `masked` *(no wells)* | `rag` *(BM25)* | `frac(m==1)` | `var_rep(m==1)` | `max_mass` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Nanbeige4.3-3B` @ 32K | `vt` (repeating filler) | **90.0** | 76.0 | 40.0 | — | 0.379 | **91.8%** | 3,795 |
| `Nanbeige4.3-3B` @ 32K | **`vt_essay` (PG prose)** | **0.0** *(−90.0)* | **28.0** | 22.0 | **40.0** | **0.098** | **11.4%** | **20,990** |
| `Nanbeige4.3-3B` @ 128K | `vt` (repeating filler) | **72.0** | 94.0 | 34.0 | — | 0.312 | **91.0%** | 19,495 |
| `Nanbeige4.3-3B` @ 128K | **`vt_essay` (PG prose)** | **8.0** *(−64.0)* | **30.0** | 24.0 | **46.0** | **0.070** | **12.4%** | **97,201** |
| `Qwen2.5-3B-Instruct` @ 32K | `vt` (repeating filler) | **62.0** | 84.0 | 86.0 | 86.0 | 0.431 | — | 3,874 |
| `Qwen2.5-3B-Instruct` @ 32K | **`vt_essay` (PG prose)** | **8.0** *(−54.0)* | **62.0** | 78.0 | **84.0** | **0.112** | — | **18,367** |

Nanbeige's `G`-sweep on repeating `vt` shows a clean capacity curve (`G=256/512/1024/2048` → `sgf` `8.0 / 60.0 / 90.0 / 94.0` at 32K; `22.0 / 72.0 / 94.0` at 128K) and position/order invariance at 32K (`shuffled_wp_sgf = 90.0`, `vt_shuffled = 96.0`) — **because identical filler copies collapse into a few giant wells, leaving 91%+ of `VAR` tokens unmerged at `mass=1`**. On real diverse prose (`vt_essay`), Ward's harmonic mass factor destroys those rare `VAR` tokens (`var_rep(m==1)` drops from `91.8% → 11.4%`), collapsing pure field-only `sgf` to `0.0–8.0` on both models

---

## 5. First-Principles Fix: Outlier-Protected Angular Merging (`cosine_inv`) + Sublinear Sink Bias (Exps 4, 4b, 5a, 5b)

### 5.1 Mathematical Diagnosis & Zero-Cost Mechanism
In standard Ward partner selection (`sgf/caches.py`), merging two wells $(k_i, m_i)$ and $(k_j, m_j)$ incurs cost:
$$c_{\text{ward}}(i, j) = \frac{m_i m_j}{m_i + m_j}\,\|k_i - k_j\|_2^2$$
When a rare needle or `VAR` token ($m_i = 1$) sits at distance $d$ from a background prose cluster ($m_j = 50$), its merge cost is $\frac{50}{51} d^2 \approx 0.98\,d^2$, whereas merging two background prose clusters ($m=50, 50$) costs $25\,d^2$ — **25× more expensive** On repeating filler, filler copies have $d \approx 0$ and still merge first; on high-entropy prose, background clusters have non-zero spread, so Ward systematically swallows rare `mass=1` outliers into background clusters (`test_merge_metrics_protect_outliers_on_cpu` reproduces this in a 3-well CPU unit test).

**`--merge-metric cosine_inv` (`sgf/caches.py::_merge_geometry`):** For partner selection *only* (leaving value/key centroid averaging exact), we replace $(k_i, m_i)$ with unit-normalized keys $\hat{k}_i = k_i / \|k_i\|_2$ and inverse masses $\tilde{m}_i = 1000 / m_i$. This feeds directly into the existing 65 TFLOP/s FP16 Tensor Core kernel with **zero extra memory and zero extra FLOPs**, making dense prose clusters merge with *each other* first while protecting rare `mass=1` facts. Because `cosine_inv` concentrates background prose into 1–3 giant sinks (`max_mass ≈ 25K–112K`, `log(m) ≈ +10.1–11.6`), pairing it with parameter-free **`--bias-mode sublinear`** ($\log(1 + \log m)$) prevents the prose sink from drowning pure `mass=1` wells — with **no hand-tuned mass cap**.

### 5.2 Dev Discovery (`seed=42`, `idx 0..4`, `n=5`, `Qwen2.5-3B-Instruct`, `L=32K`)
Measured from [results/colab_exp4_merge_dev/out/exp4_qwen25_merge_dev.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_exp4_merge_dev/out/exp4_qwen25_merge_dev.jsonl) and [results/colab_exp4b_ci_bias_dev/out/exp4b_qwen25_ci_bias_dev.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_exp4b_ci_bias_dev/out/exp4b_qwen25_ci_bias_dev.jsonl) (0 errors):
- **5-metric sweep (Exp 4, field-only `sgf`):** `niah_single_2` `ward 0.0 / l2 60.0 / cosine 20.0 / inv_ward 60.0 / cosine_inv 100.0`; `vt_essay` `ward 0.0 / inv_ward 40.0 / cosine_inv 36.0`; `cwe` `ward 2.0 → cosine_inv 16.0` (`frac(m==1): 0.11 → 0.98`).
- **Sink-bias softening on `cosine_inv` (Exp 4b, field-only `sgf`):** `niah_single_2` `ward 0.0 → ci_def 80.0 → ci_sub/wcap4/bias0 100.0`; `niah_multivalue` `ward 5.0 → ci_def 50.0 → ci_sub/wcap4/bias0 65.0`; `vt_essay` `ward 0.0 → ci_def 36.0 → ci_sub 44.0 / ci_wcap4 48.0`; 6-task field-only macro `18.2 → 48.2 (sublinear) / 48.8 (wcap4)`.

### 5.3 Preregistered Held-Out Cross-Model Confirmation (`seed=1234`, `idx 10..19`, `n=10`)
Locked on dev `seed=42` (`cosine_inv` with `wcap=4` and parameter-free `sublinear`), then evaluated **once** on strictly held-out `seed=1234` (`n=10`) across **both** model families and **both** 32K and 128K

#### A. `Nanbeige/Nanbeige4.3-3B` — Held-Out `seed=1234`, `n=10` (32K & 128K, `G=1024`, `411.1 MiB` res / `944.6 MiB` alloc, `~884 tok/s`)
Measured from [results/kaggle_exp5b_nb_held/out](file://~/Documents/Development/sgf-nanbeige/results/kaggle_exp5b_nb_held/out) (80 docs, 0 errors):

| Length & Task (`n=10`, held-out) | `ward_sgf` *(field-only)* | **`cosine_inv_sgf_sub`** *(0 free params, field-only)* | **`cosine_inv_sgf` (`wcap4`)** | **Field-Only Δ** | `rag` *(BM25)* | `masked` | `ward_orb_cap4` | `ci_orb` (`wcap4`) | `frac(m==1)` (`w→ci`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **32K `niah_single_2`** *(PG prose)* | 0.0 | **100.0** *(10/10)* | **100.0** | **+100.0** | 100.0 | 100.0 | 100.0 | 100.0 | 0.10 → **0.99** |
| **32K `vt_essay`** *(5-hop, PG prose)* | 0.0 | **80.0** *(2× RAG)* | **80.0** | **+80.0** | 40.0 | 22.0 | 26.0 | 24.0 | 0.10 → **0.98** |
| **32K `niah_multivalue`** *(4 needles)* | 5.0 | **72.5** | **75.0** | **+67.5 / +70.0** | 100.0 | 100.0 | 100.0 | 95.0 | 0.09 → **0.99** |
| **32K `vt`** *(repeating filler)* | 90.0 | **96.0** | **96.0** | **+6.0** | 56.0 | 46.0 | 80.0 | 82.0 | 0.38 → **0.99** |
| **32K `cwe`** *(whole-doc agg)* | 37.0 | **42.0** | **42.0** | **+5.0** | 0.0 | 35.0 | 37.0 | **42.0** | 0.14 → **0.97** |
| 32K `qa_1` *(SQuAD)* | 20.0 | 20.0 | 20.0 | 0.0 | **50.0** | 50.0 | 50.0 | 50.0 | 0.08 → **0.98** |
| **32K 6-Task Macro** | **25.3** | **68.4** *(above RAG)* | **68.8** | **+43.1 (+170%)** | **57.7** | 58.8 | 65.5 | 65.5 | 0.15 → **0.98** |
| **128K `niah_single_2`** *(128× comp.)* | 0.0 | **100.0** *(10/10)* | **100.0** | **+100.0** | 100.0 | 100.0 | 100.0 | 100.0 | 0.07 → **0.99** |
| **128K `vt_essay`** *(128× comp.)* | 8.0 | **54.0** *(above RAG)* | **54.0** | **+46.0** | 46.0 | 26.0 | 28.0 | 10.0 | 0.07 → **0.98** |

`var_rep_frac(m==1)` rose from **11.4% → 99.7%** (32K `vt_essay`) and **12.6% → 100.0%** (128K `vt_essay`) at identical cache footprint (`411.1 MiB` res / `944.6 MiB` alloc) and identical prefill speed (`884.1` vs `887.0 tok/s`).

#### B. `Qwen/Qwen2.5-3B-Instruct` — Held-Out `seed=1234`, `n=10` (32K, `G=1024`, `84.1 MiB` res / `193.2 MiB` alloc, `~2,233 tok/s`)
Measured from [results/colab_exp5a_qwen_held/out/exp5a_qwen25_heldout.jsonl](file://~/Documents/Development/sgf-nanbeige/results/colab_exp5a_qwen_held/out/exp5a_qwen25_heldout.jsonl) (70 docs, 0 errors; parity gate `top1_agree=1.0`, `KL=7e-7`). Note that parameter-free `sublinear` scored **identically** to `wcap=4` on all 7 tasks:

| Task (`L=32K`, `n=10`, held-out) | `ward_sgf` *(field-only)* | **`cosine_inv_sgf_sub`** *(0 free params, field-only)* | **Field-Only Δ** | `rag` *(BM25)* | `masked` | `ward_orb_cap4` | **`ci_orb_sub`** | `frac(m==1)` (`w→ci`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`niah_single_2`** *(PG prose)* | 30.0 | **100.0** *(10/10)* | **+70.0** | 100.0 | 100.0 | 100.0 | **100.0** | 0.11 → **0.98** |
| **`vt_essay`** *(5-hop, PG prose)* | 8.0 | **56.0** *(7× Ward)* | **+48.0** | **84.0** | 78.0 | 58.0 | 52.0 | 0.11 → **0.97** |
| **`niah_multivalue`** *(4 needles)* | 2.5 | **50.0** *(20× Ward)* | **+47.5** | 100.0 | 87.5 | 87.5 | **100.0** *(10/10)* | 0.11 → **0.98** |
| **`cwe`** *(whole-doc agg)* | 15.0 | **21.0** | **+6.0** | 0.0 | 3.0 | 15.0 | **21.0** | 0.11 → **0.97** |
| `vt` *(repeating filler)* | 72.0 | 64.0 | −8.0 | 86.0 | 86.0 | 84.0 | **88.0** | 0.43 → **0.97** |
| `qa_1` / `qa_2` | 10.0 / 20.0 | 10.0 / 20.0 | 0.0 | 40.0 / 40.0 | 30.0 / 40.0 | 40.0 / 40.0 | 40.0 / 40.0 | 0.09 → **0.98** |
| **3 Real-Prose Needle/VT Tasks** | **13.5** | **68.7** | **+55.2** | **94.7** | 88.5 | 81.8 | **84.0** | 0.11 → **0.98** |
| **7-Task Macro** | **22.5** | **45.9** | **+23.4 (2.04×)** | **64.3** | 60.6 | 60.6 | **63.0 (+2.4)** | 0.15 → **0.98** |

---

## 6. Limitations, Negative Findings & Open Problems

1. **BM25 orbital distraction on `vt_essay` when paired with `cosine_inv`:** On Nanbeige `vt_essay`, pure field-only `cosine_inv_sgf_sub` scores **80.0** (32K) and **54.0** (128K), whereas enabling BM25 recall (`ci_orb`) drops scores to **24.0** (32K) and **10.0** (128K). Prediction audits (`L=131072 vt_essay #11`: `ci_sgf` emits all 5 ground-truth variables `QYCAM, GGCQC, TIAHM, OYLCE, TSJOA` = `100.0`, while `ci_orb` emits `DJA, WBD, VXT, FTI, IQK` = `0.0`) show that BM25 retrieves off-target/1-shot variable chains into the recalled pool, overriding the clean chain already preserved in `cosine_inv` wells. Selective or confidence-gated orbital recall is an immediate next research step.
2. **Narrative multi-sentence QA (`qa_1`, `qa_2`) still requires retrieval:** Neither Ward nor `cosine_inv` raises field-only `qa_1`/`qa_2` above `10–20` (vs `40–80` with recall), because compressing 32K tokens of dense prose paragraphs into 1,024 slots cannot preserve arbitrary multi-token narrative spans.
3. **Unresolved aggregation capacity cliff (`cwe` @ 128K, `fwe` @ 1M):** While `cosine_inv` improves 32K `cwe` on both models (`37 → 42` on Nanbeige, `15 → 21` on Qwen), `G=1024` still hits a hard capacity cliff on 128K `cwe` (`0.0`) and 1M `fwe` (`0.0`).
4. **Scale & model breadth:** Both evaluated models are 3B-class (`Nanbeige4.3-3B`, `Qwen2.5-3B-Instruct`) at `n=5–10`; a full conference study should extend `cosine_inv` to 7B–8B models (e.g., Llama-3.1-8B, Qwen2.5-7B), larger `n >= 25`, and public real-prose long-context QA/reasoning suites (LongBench, BABILong, InfiniteBench) with 128K Full-KV ground truth on A100/H100.
5. **Memory & throughput trade-off of `G=2048` vs `G=1024`:** Note that `cosine_inv` works at `G=1024` with **zero** memory or throughput penalty (`411.1 MiB` res / `884 tok/s` on Nanbeige; `84.1 MiB` res / `2,233 tok/s` on Qwen), whereas scaling `G=1024 → 2048` cuts T4 prefill throughput (`855 → 648 tok/s`) and increases GPU scratch allocation (`934 → 1,643 MiB`).
