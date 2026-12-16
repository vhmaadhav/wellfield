# FAQ

**Is this just RAG?**
No. Every token of the document goes through the model and into the cache: recent tokens exactly, older ones
merged into fixed-size centroids. Recall then re-reads a few exact sentences on top of that. With retrieval switched
off and the opt-in `cosine_inv` merge, the field alone found the needle in 10 of 10 held-out documents at 32K and at
128K on one needle task (Kaggle T4); other tasks are weaker field-only, and field-only at 1M is not measured. The
fast `orb_compact` path is retrieval and is labelled that way. For Q&A over narrative text, retrieval is often the
better tool.

**Why not llama.cpp or vLLM?**
They are serving engines, and very good ones. This is a cache policy plus a small reference engine. With a
standard cache, this 3B model needs about 176 GiB of fp16 KV at 1M tokens (computed), and an fp8 cache would still
be about 88 GiB (computed), so it does not fit one T4 without compressing or offloading the cache. That is the part
Wellfield works on. We have not benchmarked against either engine; at short context they will be faster. The cache
could live inside them.

**How does it compare with full KV?**
Memory at 32K: 400 MiB vs 5.5 GiB measured (Kaggle T4). At 128K a full fp16 KV cache would be about 22 GiB
(computed), more than a T4 has. Quality on the same 26 held-out RULER documents at 32K (13 tasks, n=2 each, Modal
T4): full KV 89.04, Wellfield 90.00, which is a tie at this sample size. We do not quote speed against our full-KV
code; it is a slow reference, not an optimised engine.

**What about accuracy at 1M?**
Needle-in-a-haystack at 1M tokens: 15/15 documents across 8 RULER needle tasks, held-out seed (Modal T4, field +
recall). Weak spots in the same run: variable tracking 20 and word frequency 0, one document each. Counting and
broad aggregation over a whole document are not what a fixed-size cache is for. All results: [results.md](results.md).

**If the cache is fixed, where does the text go?**
The GPU cache is fixed. The original text is also kept as sentences with a BM25 index in CPU memory, so recall can
re-read exact sentences; that store grows with the document, like the file itself.

**So it is lossy?**
Yes. Older text is merged; that is the trade. It is why recall re-reads exact sentences for each question.

**Does 4-bit decode hurt answers?**
Both 1M-token runs with W4A16 weights answered correctly, but that is 2 documents. fp16 is the default.

**Why not StreamingLLM, H2O, SnapKV, KVPress or a quantized KV cache?**
Not compared yet. The baselines here are a full fp16 KV cache, a recent-window cache (sinks + window), BM25
retrieval, and our own first build. Contributions of other baselines are welcome.

**Is this the official implementation? What about the patent?**
No. It is an independent implementation written from the paper (arXiv 2612.17084, Curtis Siemens), which released
no code. The paper says the method is patent pending. The Apache-2.0 licence covers this code only. We are not
lawyers; if you plan commercial use, ask yours. See [NOTICE](../NOTICE).
