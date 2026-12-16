# LinkedIn post (draft, not posted)

Image: `launch/charts/cache_flat.png`. Optional carousel: add `prefill.png` and `decode.png`.
All numbers are Kaggle T4 (see `launch/claims.md`). `https://github.com/vhmaadhav/wellfield` goes in the first comment, not the post.

## Post

```text
A million tokens through a 3B model, on one free GPU, with a cache that never grows.

wellfield is a fixed-memory long-context engine for 3B models, measured on Nanbeige4.3-3B. The attention cache is 400 MiB (fp16-equivalent; 934 MiB allocated) at 32K tokens, at 128K, and at 1M. A plain fp16 KV cache for the same model at 1M would need about 176 GiB (computed from the model shape).

Three numbers, all measured on one free Kaggle T4:
→ 17 minutes to read a 1M-token document (fp16). Our first 1M run, on an older build, took 44.
→ 12.5 tok/s of answer at 1M context in fp16; 21.1 tok/s with 4-bit weights (2 runs so far).
→ 10.3 GiB peak GPU memory at 1M tokens (fp16), on a 16 GB card.

Why it matters: long documents usually mean a big GPU or chopping the text into pieces. Here the whole document goes into a fixed-size memory on hardware anyone can use for free.

How it works: the first tokens and the last 512 stay exact. Everything older is merged into 1,024 mass-weighted centroids per layer and head. For each question, the best-matching sentences are re-read exactly. With compression off, our forward pass matches the Hugging Face reference bit-for-bit in fp32.

Where it is not the tool: counting and broad aggregation over a whole document, and Q&A over narrative text, which still wants retrieval.

This is an independent implementation of "Fixed Memory, Long Context: Semantic Gravity Fields" by Curtis Siemens (arXiv 2612.17084). Built with Sachin.

Code and a free-T4 notebook are in the first comment. If you work with long documents on small GPUs, run it on your longest file and tell me what you get.

#LLM #OpenSource #MachineLearning
```

## First comment

```text
Code, notebook and every raw result file: https://github.com/vhmaadhav/wellfield
Every number traces to a raw result file in the repo.
```
