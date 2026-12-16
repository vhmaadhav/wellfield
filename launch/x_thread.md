# X thread (draft, not posted)

Rules this follows: one headline number per post, every number in `launch/claims.md`, Kaggle and Modal never in
the same post, the retrieval path is called retrieval, one honest line (post 8). Character counts use X's
weighting (a link counts as 23) and are re-checked by `scripts/check_launch.sh`. `https://github.com/vhmaadhav/wellfield` is a placeholder
for the public repo link.

Images:
- Post 1: `launch/charts/cache_flat.png` (chart 1)
- Post 2: `launch/charts/prefill.png` (chart 2)
- Post 4: `launch/charts/decode.png` (chart 3)
- Post 7: optional diagram of the cache layout (anchor | gist wells | recalled sentences | recent window). Not made
  yet; `reports/SGF_Report.pdf` has the parts to build one.

### Post 1 [chars: 249]

```text
A million tokens through a 3B model, on one free T4.

The KV cache never grows: the same 400 MiB (934 MiB allocated) at 32K, 128K and 1M tokens.

wellfield is open source today. Here is how fast it reads a 1M-token document, and how fast it answers:
```

### Post 2 [chars: 175]

```text
Reading: a 1M-token document goes into the cache in 17 minutes on one free Kaggle T4 (fp16, median of 4 docs).

Our first 1M run (older build) took 44 minutes on the same GPU.
```

### Post 3 [chars: 121]

```text
Kaggle gives you two T4s. Split the model across both and the same million tokens go in in 12.3 minutes (one run so far).
```

### Post 4 [chars: 187]

```text
Answering: 21.1 tok/s at 1M context with 4-bit weights (W4A16; 2 full 1M-token runs, both answers correct). fp16: 12.5 tok/s.

Each new token attends to the same fixed cache at 32K or 1M.
```

### Post 5 [chars: 182]

```text
All of it fits on a 16 GB card: peak GPU memory at 1M tokens is 10.3 GiB (fp16).

A plain fp16 KV cache for this model at 1M would need about 176 GiB (computed from the model shape).
```

### Post 6 [chars: 221]

```text
Only need a few facts? The retrieval path answers a 1M-token question in about 11 to 14 s (median, Modal T4). It picks about 1.7K tokens of matching sentences; the model never reads the rest, so it can miss what it skips.
```

### Post 7 [chars: 272]

```text
How: the first tokens and the last 512 stay exact. Everything older merges into 1,024 weighted centroids per layer and head. Per question, the best-matching sentences are re-read exactly.

Needle-in-a-haystack at 1M, field + recall: 15/15 docs (RULER, held-out, Modal T4).
```

### Post 8 [chars: 276]

```text
Not the tool for counting or broad aggregation over a whole document; Q&A over narrative text still wants retrieval.

Independent implementation of arXiv 2612.17084 (Curtis Siemens). Built with Sachin.

Code + notebook: https://github.com/vhmaadhav/wellfield
Run it on your longest document.
```

## Short version (one post)

### Short [chars: 275]

```text
A million tokens through a 3B model on one free T4, KV cache fixed at 400 MiB. Reads 1M in 17 min, answers at 12.5 tok/s (fp16). Not the tool for counting or narrative Q&A.

Independent implementation of arXiv 2612.17084 (Curtis Siemens), with Sachin: https://github.com/vhmaadhav/wellfield
```
