# Wellfield

**A million tokens through a 3B model on one free T4, with a KV cache that never grows.**

Wellfield is a fixed-memory long-context engine for 3B language models. It is an independent implementation of
"Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models" (Curtis Siemens,
[arXiv 2612.17084](https://arxiv.org/abs/2612.17084)), built on
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and ported to Qwen2.5-3B. The paper released no
code; the parts it leaves open (merge cost, write gates, recall scoring, configuration) are our own design.

> Not the official implementation. The paper discloses a pending patent; see [NOTICE](NOTICE).

![KV cache memory by context length](launch/charts/cache_flat.png)

## Numbers

Measured on a free Kaggle T4 unless the row says Modal. Medians per document. Every figure traces to a raw `.jsonl`
file through [`launch/claims.md`](launch/claims.md), and `bash scripts/check_launch.sh` recomputes them.

| what | number | n | run folder in `results/` |
|---|---|---|---|
| KV cache, fp16-equivalent | **400 MiB** at 32K, 128K and 1M tokens (934 MiB allocated) | 65 / 30 / 4 | `kaggle_res1_32klb`, `kaggle_res2_128k`, `kaggle_1m_gaps` |
| Full fp16 KV cache, same model | 5.5 GiB at 32K (measured); about 176 GiB at 1M (computed, not run) | 65 | `sgf_main_v1` |
| Read a 1M-token document, one T4, fp16 | **17.4 min** (first build: 44 min) | 4 (6) | `kaggle_1m_gaps`, `sgf_1m_v1` |
| Read a 1M-token document, two T4s | 12.3 min | 1 run | `kaggle_1m_gaps` |
| Prefill speed at 32K, fp16 | 855 tok/s (first build: 103) | 65 (50) | `kaggle_res1_32klb`, `sgf_main_v1` |
| Decode with a 1M-token context | 12.5 tok/s fp16; **21.1 tok/s** with 4-bit weights (W4A16) | 4; 2 | `kaggle_1m_gaps`, `kaggle_res1_32klb` |
| Peak GPU memory at 1M, fp16 | 10.3 GiB on a 16 GB card | 4 | `kaggle_1m_gaps` |
| Needle-in-a-haystack at 1M, field + recall (Modal T4) | 15/15 documents over 8 RULER tasks, held-out seed | 15 | `modal_proof_1m_s1234` |
| Retrieval path at 1M (Modal T4) | 11 to 14 s per question; the model reads about 1.7K tokens | 24 | `modal_proof_1m_s1234` |
| Parity with Hugging Face, compression off | bit-identical in fp32; 99.6% top-1 agreement in fp16 | 4 texts | `sgf_parity_v1` |

Charts, quality tables and caveats: [docs/results.md](docs/results.md).

## How it works

The attention cache has four fixed-size parts for every layer and KV head:

- **anchor**: the first tokens, kept exactly
- **gist wells**: everything older than the window, merged into 1,024 mass-weighted key/value centroids; heavier
  wells get a log-mass attention bias, and old text is packed into a fixed position range, so the model never sees
  a position it was not trained on
- **recalled pool**: for each question, the sentences that best match it are re-read and kept exactly
- **window**: the last 512 tokens, kept exactly

The model weights are not changed. Diagrams: [docs/architecture.md](docs/architecture.md).

## Quick start

```bash
git clone https://github.com/vhmaadhav/wellfield && cd wellfield
pip install -r requirements.txt
python3 -m pytest -q tests/test_sgf.py      # CPU tests, a few seconds

# full field + recall over a long document (needs a CUDA GPU and the model checkpoint)
python3 -m sgf.answer --model /path/to/Nanbeige4.3-3B --document notes.txt \
    --question "When did the first trial start?" --arm sgf_orb --fast-kernels
```

`sgf.answer` defaults to `--arm orb_compact`, the retrieval path: fast, but it reads only the selected sentences.
On a free GPU, open [`notebooks/wellfield_colab.ipynb`](notebooks/wellfield_colab.ipynb) in Colab or Kaggle.
Step by step: [docs/quickstart.md](docs/quickstart.md).

## When to use it, and when not

Use it to keep a whole long document in a fixed amount of GPU memory and ask about facts and chains of facts in it.

It is not the tool for counting or broad aggregation over a whole document, and question answering over narrative
text still wants retrieval. Results are on 3B models with small samples (n is given everywhere); treat them as
evidence for these settings, not as final. Speeds are T4 numbers from Kaggle and Modal, kept separate, and are not a
comparison with optimised short-context engines. [docs/faq.md](docs/faq.md) answers the usual questions.

## What is in the box

| path | what |
|---|---|
| `sgf/` | the engine (package name from the paper): Nanbeige forward, caches, recall, CUDA kernels, W4A16, RULER harness |
| `tests/` | CPU reference tests and CUDA kernel checks |
| `results/` | raw per-prompt `.jsonl` files and run states, one folder per run |
| `RUNS.md` | ledger of every run with platform, seed, n and result folder |
| `docs/` | architecture, quick start, results, reproduction, FAQ |
| `reports/` | inference guide, feasibility study, full HTML report |
| `notebooks/` | Colab and Kaggle walkthrough |
| `launch/` | launch posts, charts (`launch/charts/make_charts.py` draws them from `results/`), claims ledger |
| `kaggle/`, `tools/` | job builder, plans, runners and result audits |

## Credits

Method: Curtis Siemens, "Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models"
(arXiv 2612.17084). Implementation: Maadhav V H and Sachin. Model: Nanbeige4.3-3B. RULER generator ported from
NVIDIA/RULER (Apache-2.0); LongBench (MIT). Details in [NOTICE](NOTICE).

## Licence

Apache-2.0, see [LICENSE](LICENSE). Model weights are not included and keep their own licences. The licence covers
this code; it says nothing about any patent on the method itself (see [NOTICE](NOTICE)).
