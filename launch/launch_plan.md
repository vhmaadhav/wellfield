# Launch plan (draft)

Nothing here is sent, posted, scheduled or pushed. Every step that leaves this machine is yours.

## Order

1. **Decide the open items** in "Before posting" below. None of them can be done from here.
2. **Make the repo public** under its final name. Replace `README.md` with the public draft (`README_PUBLIC_DRAFT.md`)
   after its `[VERIFY]`/`[CONFIRM]` marks are resolved, and add `NOTICE` and `LICENSE`.
3. **Build and test the notebook on a real free Kaggle T4**, from a clean account, top to bottom. Record wall time to
   first answer at 32K and at 1M. Only after that may any post say how long trying it takes. Put the timings in
   `RUNS.md` and `launch/claims.md`.
4. **Replace `[REPO_URL]`** in `x_thread.md` and `linkedin.md`, then run `bash scripts/check_launch.sh` (the link
   counts as 23 characters on X; the counts are already computed that way).
5. **Post the X thread.** Images: chart 1 on post 1, chart 2 on post 2, chart 3 on post 4. Pin it.
6. **LinkedIn about 2 hours later**, same day, with chart 1 (or a 3-image carousel). Link in the first comment.
7. **First hour after each post:** answer replies using the bank below. Do not edit numbers in replies; link to
   the `RUNS.md` row instead.

## When to post (judgment, not data)

Tuesday to Thursday, US morning (about 8 to 10 am ET). That overlaps the European afternoon and the Indian evening,
where most open-model readers are. Avoid Friday and weekends, and avoid days with a major model release (the feed
will be full of it). This is a convention, not something measured here.

## Who to credit, and who to tag (tag only with your yes)

| who | credit in text | tag? |
|---|---|---|
| Curtis Siemens, paper author (arXiv 2612.17084) | yes, in post 8 and LinkedIn | ask first. If yes, tag on the last post only, framed as credit, no ask of them |
| Nanbeige (model authors) | name the model in replies and README | ask first. A tag is a public ask; only after you have read the model licence |
| Sachin | "Built with Sachin" | ask Sachin which handle, if any, to use |

## Before posting (decisions only you can make)

- **Name.** The repo and README say "SGF on Nanbeige4.3-3B" / "SGF-style"; nothing in the repo is called
  wellfield yet. Pick one public name and use it everywhere.
- **Patent.** The paper says the method is patent pending (paper §1 and §11, quoted in
  `reports/SGF on Nanbeige4.3-3B feasibility.md`). The public README draft points to a `NOTICE` file that does not
  exist. Decide what the notice says, and whether to get advice before release. Nothing in the posts may say the
  code is free to use commercially.
- **Licences.** Nanbeige4.3-3B licence text not checked here; project licence not chosen (`[CONFIRM]` in the draft).
- **Notebook.** It does not exist yet. The thread and LinkedIn both promise one; either build and test it (step 3)
  or change "Code + free-T4 notebook" to "Code".
- **Clean the public front page.** `README.md` still shows the older build (378 MiB cache, the first 1M run with
  broken answers), and `RUNS.md` uses exclamation-mark wording that the posts deliberately avoid. Update both
  before linking them; readers will hold the posts to whatever the repo says.
- **"Open source" needs a LICENSE file.** Post 1 and the hashtag say open source; that is only true once a licence
  is in the repo (and the `NOTICE` says what the patent status means).
- **Two T4s, one run.** Post 3 (12.3 min) is a single run on a dev-seed document. Keep it with "(one run so far)",
  or rerun on the held-out seed first.

## First-hour reply bank

Short, plain, with one link each. Numbers are from `launch/claims.md`; platforms are never mixed in one answer.

**1. "Is this just RAG?"**
No. Every one of the 1M tokens goes through the model and into the cache: recent tokens exactly, older ones
merged into fixed-size centroids. Recall then re-reads a few exact sentences on top of that. To check the field on
its own, we ran it with retrieval switched off: on one needle task, with the `cosine_inv` merge option, it found the
needle in 10 of 10 held-out documents at 32K and at 128K (Kaggle T4). Other tasks are weaker field-only, and
field-only at 1M is not measured. The fast retrieval path in the repo is retrieval, and it is
labelled that way. Where plain retrieval is the better tool (Q&A over narrative text), we say so.

**2. "Why not llama.cpp or vLLM?"**
They are serving engines, and very good ones. This is a cache policy plus a small reference engine. With a
standard KV cache, a 3B model at 1M tokens needs about 176 GiB in fp16 (computed from the model shape),
so it does not fit one T4 without some form of cache compression or offload. That is the part we work on. We have not
benchmarked against either engine, and at short context they will be faster. Even an fp8 KV cache would be
about 88 GiB at 1M (computed). The cache could live inside them; we
would welcome help.

**3. "How does it compare to full KV?"**
Memory, at 32K: 400 MiB vs 5.5 GiB measured (Kaggle T4). At 128K a full fp16 KV cache
would be about 22 GiB (computed), more than a T4 has. Quality, same 26 held-out RULER documents at 32K (13 tasks, n=2 each, Modal T4):
full KV 89.04, wellfield 90.00. With n=2 per task, read that as a tie, not a win. We do not quote speed against our full-KV
code: it is a slow reference, not an optimised engine.

**4. "What about accuracy?"**
At 1M tokens, needle-in-a-haystack: 15/15 documents across 8 RULER needle tasks, held-out seed (Modal T4). Weak
spots in that same run: variable tracking 20 and word-frequency counting 0, one document each. Counting and broad
aggregation over a whole document is not what a fixed-size cache is for. Every result with its seed and `n` is
in `RUNS.md`.

**5. "Patent?"**
The paper discloses that the method is patent pending. We wrote this implementation from the paper; the paper
did not release code. See `NOTICE` in the repo. We are not lawyers; if you plan commercial use, ask yours.

**Other likely replies**
- "Why not compare with StreamingLLM, H2O, SnapKV, KVPress or a quantized KV cache?": fair; we have not run those
  here. Our comparison points are our own first build and a full fp16 KV cache. Happy to add any of them.
- "Does the 4-bit build hurt answers?": both W4A16 1M runs answered correctly, but that is 2 documents; the fp16
  numbers are the ones we lead with.
- "If the cache is fixed, where does the text go?": the GPU cache is fixed. The original text is also kept, as
  sentences with a BM25 index in CPU memory, so recall can re-read exact sentences; that store grows with the
  document like the file itself does.
- "So it's lossy": yes, older text is merged, that is the trade. It is why recall re-reads exact sentences for each
  question, and why counting over a whole document is listed as not the right use.
- "n=2 is tiny" (W4A16 decode): agreed; it is labelled n=2 everywhere. The fp16 figure (12.5 tok/s, n=4) is the
  conservative one.
- "Modal isn't free": correct; every free-T4 claim in the posts is a Kaggle number. Modal numbers are labelled
  Modal.
- "Free T4 limits": Kaggle sessions have a time limit and a weekly GPU quota; a 1M-token read (17 min) fits well
  inside one session. Link Kaggle's own docs rather than quoting a number.
