# Overnight Mission Summary — Fixed-Memory 1M-Context Nanbeige4.3-3B on Tesla T4

**Branch:** `overnight/best` (local commits only; `main` untouched, nothing pushed to GitHub)  
**Hardware:** NVIDIA Tesla T4 (single T4 for all SGF / compact runs; 2× T4 only for Full-KV 32K reference & TP2 profile)  
**Platform Note:** Kaggle T4×2 queued `sgf43-prof0` for >39 min without starting; per user approval, GPU execution moved to Modal (`<modal-workspace>`, \$10.00 hard spend cap). All Modal apps and containers are verified stopped (`0` active containers). Every number below is **measured** and linked to its result file unless explicitly labeled as an estimate.

---

## 1. Headline Scorecard (Measured Results on Separate RULER Seed `1234`)

All hyperparameters and retrieval/kernel changes were chosen on **dev `seed=42`** (`results/modal_phase1_dev`, `results/modal_phase2_dev_tune`) and evaluated unchanged on a **separate random seed `1234`** (`results/modal_proof_32k_s1234`, `results/modal_proof_1m_s1234`). Caveat: `seed=1234` is a different random draw of the same synthetic RULER generator and prompt templates (not an out-of-distribution benchmark), and sample sizes are small (`n=2` per task at 32K and 1M; `n=1` on the 4-task paired 1M cap diagnostic).

| Metric | Baseline (measured) | Measured Result (`seed=1234`) | Interpretation & Source |
|---|---|---|---|
| **RULER @ 32K — Full Fixed-Memory `sgf_orb` (all 13 tasks, `n=2` = 26 samples)** | 82.1 (10/13 tasks, `results/sgf_main_v1`) | **90.00** FP16 / **89.10** W4A16-Hybrid vs **89.04** Full-KV on exact same 26 samples (400 MiB vs 5,632 MiB cache; 36.8 s / 32.4 s vs 67.0 s on 1× T4 vs 2× T4) | **Matches Full-KV** (`+0.96` is within `n=2` sampling/decoding noise; Full-KV dropped one sample each on `multikey_1` and `multiquery`) at **14× smaller cache** and ~1.8–2.1× faster wall time — `results/modal_proof_32k_s1234/out/proof32k_sgf_v2_cap4_fp16.jsonl` |
| **RULER @ 1M — Full Fixed-Memory `sgf_orb` (400 MiB flat cache, 1× T4)** | 50.0 (6/13 tasks, `n=1`, `results/sgf_1m_v1`) | **82.00 macro** across 10 completed tasks (**89.41 micro**, 17 docs): **8/8 NIAH = 100.0** (`15/15` docs), `vt` = 20.0 (`n=1`), `fwe` = 0.0 (`n=1`); `qa_1`/`qa_2` interrupted by \$10 Modal spend cap | **Partial result (headline: 82.00 macro on 10 tasks).** All 8 NIAH tasks hit 100.0 at 1,027–1,129 tok/s (~16.4 min/doc, 2.7× faster than 44 min), while `vt`/`fwe` and unfinished `qa_1`/`qa_2` are being tested on Kaggle (`<kaggle-user>/sgf43-1m-gaps`) — `results/modal_proof_1m_s1234/out/proof1m_sgf_*.jsonl` |
| **1M Lossy Pre-Retrieval Baseline (`orb_compact`, NOT full-doc SGF; reads ~1.7K of 1.05M tokens)** | ~44 min full SGF prefill (`results/sgf_1m_v1`) | **95.83 RULER avg** (`23/24` docs = 100.0, all 12 feasible tasks, `n=2`), **10.9 s median** (`6.0–14.4 s`, W4A16-Hybrid) / **13.6 s median** (FP16), **318 MiB cache** | **Lossy RAG / document-QA baseline** (model only reads ~1,674 tokens after BM25+multi-hop pre-selection, not fixed-memory compression over all 1M tokens) — `results/modal_proof_1m_s1234/out/proof1m_compact_v2_w4hyb.jsonl` |
| **T4 Kernel & Quantization Profile (35/35 pytest pass on Modal T4×2)** | ~400 tok/s prefill, 6.3–7.3 tok/s decode (`results/sgf_1m_v1`, `results/inference_t4/ref`) | **1,129 tok/s** single-T4 prefill; **27.02 tok/s** graphed W4A16+W8 decode; **1,545 tok/s** 2×T4 TP2 prefill | **Measured on Modal T4×2** (independent Kaggle T4×2 verification running in `<kaggle-user>/sgf43-1m-gaps`) — `results/modal_profile_v4/profile.json` |
| **Resident KV Cache** | 378–396 MB flat (`R=384`) | **378.2 MiB** (`R=384`) / **400.2 MiB** (`R=512`) flat from 32K to 1M (`sgf_orb`); **317.7 MiB** on 1M `orb_compact` (vs 5,632 MiB Full-KV @ 32K, ~180 GB est. @ 1M) | **Flat ~400 MiB on 1× T4** — `results/modal_proof_1m_s1234` |

> Note on feasible 1M tasks: `cwe` cannot be generated at 1,048,576 tokens because the underlying RULER word pool is too small, leaving 12 feasible RULER tasks at 1M tokens.

---

## 2. Step-by-Step Findings & Ablations

### 2.1 Root Cause of 1M `sgf_orb` Collapse — Paired `recall_cap_1m` Diagnostic (Dev `seed=42`)
Source: `results/modal_phase1_dev/out/diag1m_*.jsonl` (`L=1,048,576`, `n=1`, paired capped `--recall-mass-cap 4` vs. uncapped decodes from the **exact same** 1M-token SGF field).

| 1M Task | Uncapped Score | Capped (`cap=4`) Score | Uncapped Prediction (excerpt) | Capped Prediction (excerpt) | Prefill tok/s | Resident Cache |
|---|---|---|---|---|---|---|
| `niah_single_2` | 100.0 | **100.0** | `**9375710**. This number appears...` | `**9375710**. This appears directly...` | 1,039.7 | 378.2 MiB |
| `niah_multikey_1` | 100.0 | **100.0** | `**5374922**.` | `**5374922**. This appears directly...` | 1,068.0 | 378.2 MiB |
| `niah_multivalue` | **0.0** | **100.0** | `:::: are are are are are are...` | `1. **3351868** 2. **8526486** 3. **8077999** 4. **9997381**` | 1,038.5 | 378.2 MiB |
| `niah_multiquery` | **0.0** | **100.0** | `::: which numbers are mentioned...` | `- curved-skating: 5394880 - dirty-stress: 8412769 ...` | 1,013.4 | 378.2 MiB |
| **4-Task Mean** | **50.0** | **100.0 (+50.0)** | Log-mass drowning collapse | **4/4 exact multi-value & multi-query recall** | **1,039.9** | **378.2 MiB** |

**Diagnosis confirmed:** At 1M tokens in `G=1024` wells, average well mass is `~900` (peaks `>10,000`), so `+log(M) ≈ +7..+11` (a 1,000×–50,000× softmax prior) drowns the recalled pool (`bias=0`). Capping effective well mass to `4` (`+log(4) = 1.39`) whenever recalled tokens are present restores all 4 values of `niah_multivalue` and all 4 keys of `niah_multiquery`.

### 2.2 Dev Tuning on `seed=42` (32K Cap Sweep & 1M Compact Tuning)
Sources: `results/modal_phase1_dev`, `results/modal_phase2_dev_tune`.

- **32K `--recall-mass-cap` & quantization sweep (`n=2`, all 13 tasks = 26 samples, `seed=42`)**:
  - `cap=2` (FP16): **88.33** (`vt #0` degraded to 60.0 — cap too aggressive)
  - `cap=2, boost=2.0` (`n=1`): **92.31** vs **93.85** without boost (`vt #0` 80.0 vs 100.0) → rejected artificial boost
  - `cap=4` (FP16): **89.49** (`100.0` on all 8 NIAH, `vt`, `qa_1`)
  - `cap=4` (`w4a16_hybrid_lm8`): **89.87** (no accuracy loss vs FP16, 19.84 tok/s decode)
  - `cap=8` (FP16): **89.87**
  - **Locked choice:** `--recall-mass-cap 4` (established on both 32K and 1M dev runs).
- **1M `orb_compact` progression (`seed=42`, all 12 tasks)**:
  - Phase 1 baseline (`--compact-context 96`, `n=1`): **89.44** in 13.0 s (`vt=40.0` because RULER's 1-shot VT example is 500 tokens long and was truncated by the 64-token prefix; `fwe=33.3`).
  - Phase 2 (`--recall-v2` with verbatim deduplication + `--compact-prefix 600 --compact-context 0 --R 512`, `n=2`, 24 docs): **93.06** (`vt` rose `40.0 → 100.0` on both samples) in **10.2 s median** (`w4a16_hybrid_lm8`, 27.64 tok/s decode, 318 MiB cache) and **13.2 s median** (FP16, identical **93.06**).
- **Multi-hop QA fix (`qa_2 #1`, `Chief of Protocol`)**: Auditing `modal_phase2_dev_tune` showed `select_v2` found Hop 0 (`Kiss and Tell ... Shirley Temple`) and Hop 1 (`Shirley Temple` 2-token heading), then wasted budget on 11 distractor expansions and stopped at `+1` sentence (one sentence short of `Chief of Protocol`). Focusing multi-hop frontier on top-3 hits, tightening Hop 2+ IDF cutoff to `0.75 * max_idf`, and expanding short headings (`<= 12` tokens) forward `+2` sentences flipped `qa_2 #1` retrieval from `hit=False` to `hit=True` (`ref_sel=1.0` confirmed on held-out 1M `orb_compact`).

---

## 3. Held-Out `seed=1234` Proof Results

### 3.1 32K Held-Out Proof — All 13 Tasks, `n=2` (26 Samples, Exact Same Inputs)
Source: `results/modal_proof_32k_s1234/out/*.jsonl` (0 errors, 0 budget stops, audited via `tools/audit_run.py`).

| Task (`L=32,768`, `n=2`) | Full-KV (2×T4, 5,632 MiB) | `sgf_orb` FP16 (1×T4, 400 MiB) | `sgf_orb` W4H (1×T4, 400 MiB) | `orb_compact` W4H (1×T4, 295 MiB) |
|---|---:|---:|---:|---:|
| `niah_single_1` | 100.0 | **100.0** | **100.0** | **100.0** |
| `niah_single_2` | 100.0 | **100.0** | **100.0** | **100.0** |
| `niah_single_3` | 100.0 | **100.0** | **100.0** | **100.0** |
| `niah_multikey_1` | 50.0 | **100.0** | **100.0** | **100.0** |
| `niah_multikey_2` | 100.0 | **100.0** | **100.0** | **100.0** |
| `niah_multikey_3` | 100.0 | **100.0** | **100.0** | **100.0** |
| `niah_multivalue` | 87.5 | **100.0** | **100.0** | **100.0** |
| `niah_multiquery` | 75.0 | **100.0** | **100.0** | **100.0** |
| `vt` | 100.0 | **100.0** | **100.0** | **100.0** |
| `cwe` | **95.0** | 20.0 | 25.0 | 0.0 |
| `fwe` | 100.0 | **100.0** | 83.3 | **100.0** |
| `qa_1` | 100.0 | **100.0** | **100.0** | **100.0** |
| `qa_2` | 50.0 | 50.0 | 50.0 | 50.0 |
| **Macro Avg (13 tasks)** | **89.04** | **90.00 (+0.96)** | **89.10 (+0.06)** | **88.46 (-0.58)** |
| Median Wall / Sample | 66.95 s | **36.84 s** (1.82×) | **32.41 s** (2.07×) | **4.61 s** (14.5×) |
| Median Prefill tok/s | 621.8 | **1,032.6** | **1,112.7** | **1,298.6** |
| Median Decode tok/s | 7.60 | **13.93** (1.83×) | **25.00** (3.29×) | **28.06** (3.69×) |

**Notes on 32K held-out:**
- `sgf_orb` FP16 scored **100.0 on 23/26 samples** (including **100.0 on `fwe`** purely from SGF's `log(M)` mass bias with `selected=0`).
- Even **Full-KV** scored `0.0` on `qa_2 #1` (`Chief of Protocol`) because Nanbeige4.3-3B writes a 30-token preamble (`"The woman who portrayed Corliss Archer in the film *Kiss and Tell* is **Shirley Temple**. Based on..."`) that exhausts RULER's `max_new_tokens=32` cap before naming the office.
- `cwe` remains a real fixed-capacity limitation of `G=1024` Ward compression at 32K: 10 common words appear 30 times each (~the mean well mass of `32`), so their centroids mix with ~3,000 uncommon entries. We deliberately did **not** add a task-specific Python word counter.

### 3.2 1M Held-Out Proof — All 12 Feasible Tasks, `n=2` (`L=1,048,576`)
Source: `results/modal_proof_1m_s1234/out/*.jsonl` (1× Tesla T4 per job).

| Task (`L=1,048,576`) | `orb_compact` FP16 (`n=2`, 318 MiB) | `orb_compact` W4H (`n=2`, 318 MiB) | `sgf_orb` FP16 (400 MiB flat) | `sgf_orb` Prefill tok/s |
|---|---:|---:|---:|---:|
| `niah_single_1` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,091.7 |
| `niah_single_2` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,128.6 |
| `niah_single_3` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,043.2 |
| `niah_multikey_1` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,074.8 |
| `niah_multikey_2` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,049.9 |
| `niah_multikey_3` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,032.3 |
| `niah_multivalue` | 100.0 | **100.0** | **100.0** (`n=1`*) | 1,026.6 |
| `niah_multiquery` | 100.0 | **100.0** | **100.0** (`n=2`) | 1,093.6 |
| `vt` | 100.0 | **100.0** | 20.0 (`n=1`*) | 1,031.5 |
| `fwe` | 100.0 | **100.0** | 0.0 (`n=1`*) | 1,042.4 |
| `qa_1` | 100.0 | **100.0** | *cap stop* | — |
| `qa_2` | 50.0 | 50.0 | *cap stop* | — |
| **Aggregate** | **95.83** (`23/24` = 100) | **95.83** (`23/24` = 100) | **82.00 macro (10 tasks) / 89.41 micro (17 docs)** | **1,061 median** |
| **Wall Time / 1M Doc** | **13.6 s med** (`7.0–16.5 s`) | **10.9 s med** (`6.0–14.4 s`) | **982 s med** (~16.4 min, 2.7× vs 44 min) | — |
| **Decode tok/s** | 14.70 | **26.66** | 13.66 | — |

\* *Modal workspace `<modal-workspace>` hit its \$10.00 hard spend cap at 04:58 IST while running the 12 parallel 1M `sgf_orb` jobs, after completing both 24-doc `orb_compact` arms, 7 full `n=2` `sgf_orb` tasks, and 3 `n=1` `sgf_orb` tasks (`niah_multivalue`, `vt`, `fwe`), interrupting `qa_1`, `qa_2`, and the 3 second samples.*

**Diagnosis of the two 1M `sgf_orb` misses (`fwe=0.0`, `vt=20.0`):**
1. **`fwe #0` (`score=0.0`, `pred='\nj, j, and g.\nj, j, and g.'`)**: Because `select_v2`'s specificity gate returned `selected=0`, `--recall-mass-cap 4` did **not** activate (`self.r == 0`). At 1M tokens, uncapped well masses average `~1,000` (`+log(M) ≈ +7..+10`), causing log-mass attention collapse even without recalled tokens. Setting `--well-mass-cap` (e.g. `16–64`) on all reads is the immediate next experiment to test.
2. **`vt #0` (`score=20.0`, `ref_sel=1.0`, `pred='ELM, DNM, OHH, DDZ, IPPNY'`)**: All 5 assignments were retrieved (`ref_sel=1.0`), yet 4 of 5 variable names were corrupted because the 500-token 1-shot VT example at the start of the 1M doc was compressed into gist wells (unlike `orb_compact --compact-prefix 600`, which scored **100.0** on the exact same 2 samples).

---

## 4. Inference Engineering & T4×2 Kernel Profile

Source: `results/modal_profile_v4/profile.json` (35/35 GPU + CPU tests passed in `10.39 s` on `Tesla T4 × 2`, PyTorch `2.11.0+cu130`).

| Configuration (T4, `G=1024 W=512 B=256 R=384`, `T=512` prefill / `T=1` decode) | Prefill 512 (ms) | Prefill tok/s | `ward_min` (ms) | Decode (ms/tok) | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Portable PyTorch (`torch`) | 858.8 | 596 | — (363.6 merge) | 102.46 | 9.76 |
| Baseline CUDA (`cuda_default`, Astra batched merge) | 546.5 | 937 | 70.95 | 73.99 | 13.52 |
| **Fused CUDA + 8-padded Tensor Core Ward (`cuda_fast_ward16` + Graph)** | **453.5** | **1,129** | **33.23** | **68.81** | **14.53** |
| **Hybrid W4A16 + W8 `lm_head` + Graph (`w4a16_hybrid_lm8`)** | **455.6** | **1,124** | **34.24** | **37.04** | **27.00** |
| **Pure W4A16 + W8 `lm_head` + Graph (`w4a16_lm8`)** | 527.0 | 971 | 33.42 | **37.01** | **27.02** |
| **2×T4 Tensor Parallelism (`tp2`, FP16 / Hybrid)** | **331.3** | **1,545** | — | 72.35 / 84.30 | 13.82 / 11.86 |

**Micro-benchmarks (`results/modal_profile_v4/profile.json`):**
- **8-aligned SDPA (`N=1808` vs `N=1803`)**: `3.819 ms` vs `4.786 ms` (**20.2% faster** Turing CUTLASS `mem_efficient` path).
- **Custom W8A16 `lm_head` GEMV**: `3.885 ms → 1.887 ms` (**2.06× faster**, **274.8 GB/s** = 86% of T4 320 GB/s peak HBM bandwidth).
- **Custom W4A16 `gate_up` / `down` GEMV**: **2.59×** (`0.505 → 0.195 ms`, 180 GB/s) / **2.41×** (`0.261 → 0.108 ms`, 162 GB/s).
- **Loop-1 vs. Loop-2 self-speculation probe**: Measured top-1 agreement only `30.47%` (`KL=8.37`) — Nanbeige4.3-3B relies heavily on Loop 2, so Loop-1 drafting was deliberately skipped rather than adding unproductive complexity.
- **2×T4 TP2 note**: Accelerates 1M prefill to **1,545 tok/s** (~11.3 min/doc), while `T=1` decode is bottlenecked by 88 sequential PCIe all-reduces (no NVLink on T4).

---

## 5. Bugs Found & Fixed During Mandatory Audits

Every bug below was caught by running tests, auditing raw logs/profiles, or reading failing `pred` strings — and fixed behind flags with regression tests in `tests/test_fast.py`:

1. **NVRTC scalar `float` vs `double` ABI mismatch (`sgf/cuda_ops.py`)**: `torch.cuda._compile_kernel` marshals Python floats as `ctypes.c_double`; 7 CUDA kernels declared `float` parameters and read garbage low-32 bits (`test_sgf_decode_attn_and_graph_matches_portable` failed with `maxdiff=1.958`). Fixed by accepting `double` and casting `(float)` inside all 7 kernels (`35/35` GPU tests pass).
2. **TP2 `cuda:1` NaN (`sgf/tp2.py`)**: Missing `with torch.cuda.device(d1):` context caused NaN logits on GPU 1 in `test_tp2_matches_single_gpu`. Fixed with explicit device guards + synchronous fallback reduce (`35/35` pass).
3. **Silent 40× Turing Tensor Core fallback in `ward_fp16` (`sgf/cuda_ops.py`)**: Non-multiple-of-8 well counts `n` after sink filtering caused cuBLAS `hgemm` to drop off Tensor Cores (`ward_min` stuck at `73.7 ms`). Padding `Kc` to `(n + 7) & ~7` + `__fdividef` cut `ward_min` from **73.7 ms → 33.2 ms** (2.22× faster).
4. **ABI register spill in `sgf_decode_s1` (`sgf/cuda_ops.py`)**: Non-inlined `sincosf` + idle second warp (`block=(64,1,1)` on `d=64`) slowed decode attention. Replaced with 1-warp zero-sync reduction + inline Cody-Waite `__sincosf` + `__expf`, pushing graphed decode to **27.02 tok/s**.
5. **Non-contiguous scratch views (`sgf/caches.py`)**: 2D slicing `sc["k_buf"][:, :N_pad]` created strided views passed to flat-pointer CUDA kernels. Fixed with 1D flat buffers + `.view(...)`.
6. **Sample cache regeneration waste (`sgf/run_ruler.py`)**: `--n 1` missed pregenerated `__n2__` 1M files. Added prefix reuse (`rows[:n]`) since RULER draws samples sequentially.
7. **Profile OOM (`sgf/profile_inference.py`)**: Loaded a second FP16 model before freeing the hybrid model. Fixed deletion order.
8. **VT 1-shot truncation in `orb_compact` (`sgf/run_ruler.py`, `sgf/orbital.py`)**: RULER's VT 1-shot example is 500 tokens; `--compact-prefix 600` jumped 1M `vt` from **40.0 → 100.0**.
9. **1M boilerplate duplication in `select_v2` (`sgf/orbital.py`)**: Repeated paragraphs at 1M tokens filled the recall pool with identical copies. Added verbatim normalized-text deduplication.
10. **Multi-hop QA drift & heading truncation (`sgf/orbital.py`)**: Expanding all 12 hop-0 hits polluted Hop 1, and `neighbors=1` stopped 1 sentence short after 2-token headings (`Shirley Temple`). Focused frontier on top-3 hits + forward `+2` heading continuation (`qa_2 #1` `ref_sel`: `0.0 → 1.0`).

---

## 6. Modal Spend Accounting & Cleanup

| Run | Hardware | Est. USD | Status |
|---|---|---:|---|
| `modal_prep_short` + `modal_prep_1m` (model + 4K/16K/32K/1M dev & held-out) | CPU | \$0.06 | Complete |
| `modal_profile_v1..v4` (35 GPU tests + full T4×2 profiles) | T4:2 | \$0.20 | Complete |
| `modal_phase1_dev` (1M paired diag + 1M compact + 32K dev sweep) | T4 / T4:2 | \$1.49 | Complete |
| `modal_phase2_dev_tune` (1M compact `p=600` `n=2` + 32K cap sweep `n=2`) | T4 | \$1.04 | Complete |
| `modal_proof_32k_s1234` (held-out 32K `n=2` vs Full-KV, all 13 tasks) | T4 / T4:2 | \$0.94 | Complete |
| `modal_proof_1m_s1234` (held-out 1M `n=2`, 48 compact + 17 full `sgf_orb` docs) | T4 | ~\$6.27 (hit \$10 cap) | Partial (all compact + 10/12 `sgf_orb` tasks) |
| **Total** | | **\$10.00 cap reached** | **0 running apps / 0 containers** |

---

## 7. Concrete Next Steps

1. **Test `--well-mass-cap` (e.g. `16` or `32`) on 1M `fwe` (`sgf_orb`)**: Prevents uncapped `log(M) ≈ +10` attention collapse when `self.r == 0` while preserving relative frequency ordering for Zipfian `fwe`.
2. **Finish `qa_1` and `qa_2` on 1M `sgf_orb` (`seed=1234`)** (2 single-T4 jobs, ~16 min each, ~\$0.36) and test **preserving leading anchor/prefix (`--anchor-len 512` or `--pre-tokens` in `sgf_orb`)** to see if 1M `sgf_orb` `vt` jumps from `20.0 → 100.0` like `orb_compact` did.
3. **Add `sgf_orb` + `w4a16_hybrid_lm8` + `tp2` prefill benchmark** for 1M documents (~11.3 min prefill on 2×T4, single-GPU graphed 27 tok/s decode).
4. **Open PR when ready** after reviewing commits on `overnight/best` (all new behavior is strictly flag-gated; default path unchanged and `pytest -q tests` passes).
