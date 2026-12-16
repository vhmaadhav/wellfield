# How good ML launches are written (research notes)

Gathered from pages actually fetched or returned by search. No X post could be read: the read-only X connector
failed to start and web search returned no X posts for these projects (see `IMPOSSIBLE.md`). The examples are
therefore launch blogs and Hacker News threads, which is where the replies are readable anyway. Paraphrased, not
quoted.

## Examples

| # | launch | link | verified | what it led with | what we borrow |
|---|---|---|---|---|---|
| 1 | vLLM launch blog | https://vllm.ai/blog/2023-06-20-vllm | fetched | the problem (serving is slow and costly), then one multiplier (up to 24x throughput vs HF Transformers, 3.5x vs TGI), paired throughput charts, an animation of the KV blocks, `pip install` | one headline number against a baseline people know, the chart right under it, one install line |
| 2 | KVPress on the Hugging Face blog | https://huggingface.co/blog/nvidia/kvpress | fetched | a memory number readers feel: 330 GB of KV cache for 1M tokens on a 70-billion-parameter model | lead with the memory wall; we go further and put our own number next to it |
| 3 | StreamingLLM project page | https://hanlab.mit.edu/projects/streamingllm | fetched | one capability line, then the mechanism (attention sinks); 4 million tokens stable, 22.2x vs sliding-window recompute | a list of where it is already integrated is strong social proof, once we have any |
| 4 | StreamingLLM on Hacker News | https://news.ycombinator.com/item?id=37740932 | fetched (421 points, 65 comments) | the paper title, no marketing | replies attacked the unbounded-length wording: a bounded window does not recall distant text, and one reader got hallucinated answers on a book. The authors added an FAQ. We say "fixed memory", never "unbounded", and put the honest line in the thread itself |
| 5 | llama.cpp thread on Hacker News | https://news.ycombinator.com/item?id=49267928 | fetched (364 points, 164 comments); a discussion, not a launch | n/a | replies go after config folklore and copy-pasted flags; give one tested command path, say what is immature |
| 6 | Unsloth "Show HN" | https://news.ycombinator.com/item?id=38487199 | search snippet only | three numbers in the title: 80% faster, 50% less memory, 0% accuracy loss | numbers in the first line, with the accuracy cost stated next to the speed |
| 7 | FlashInfer introduction post | https://flashinfer.ai/2024/02/02/introduce-flashinfer.html | search snippet only | a kernel library post: mechanism, then benchmarks, then the open repo | say plainly what it is (a library / cache policy) and its licence (Apache) |
| 8 | Free-Colab fine-tune post (Hugging Face community) | https://huggingface.co/blog/sergiopaniego/trl-colab-cli | fetched | a first-person "one prompt, free T4, done in minutes" story with the full runnable prompt and an honest debugging aside | "free T4" works when the reader can rerun it; ship the notebook, not a promise |

## The ceiling: the pattern of the best ones

1. **Hook:** a concrete capability or cost in the first line, no adjectives (1M tokens, one free T4, a cache that
   never grows).
2. **One number per beat,** each against a baseline people already understand. Ours is our own first run (never
   our full-KV reference, which is a slow baseline).
3. **One picture** that survives a screenshot without the caption: title, units, platform, `n`, and the caveat on
   the image itself.
4. **One link and one ask,** at the end.
5. **One honest line,** plain and confident. In the StreamingLLM thread the missing caveat became the whole
   discussion; stating it first takes that reply away.
6. **What gets attacked:** loose words ("unbounded"), unclear baselines, tiny `n` shown as a headline, numbers that
   mix hardware or configs, and anything that sounds like retrieval sold as memory. Every one of those is checked
   by `scripts/check_launch.sh` or answered in `launch_plan.md`.

## Numbers we are allowed to use

Only the ones in `launch/claims.md`, each with its raw file, platform and `n`. Kaggle and Modal never share a
claim; "free T4" always means Kaggle.
