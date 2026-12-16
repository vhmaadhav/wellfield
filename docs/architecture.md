# Wellfield architecture

Wellfield is a fixed-memory KV cache for an unmodified language model, plus an exact-text recall path. This page shows how the pieces fit. Diagrams are [Mermaid](https://mermaid.js.org/) and render on GitHub.

Python package: `sgf/` (the working name from the paper we reimplement). File references point at the code.

## 1. System overview

```mermaid
flowchart LR
    DOC["Document + question"] --> SPLIT["split_tail<br/>body | question<br/>sgf/orbital.py"]
    SPLIT -->|body| PRE["Chunked prefill<br/>512 tokens at a time"]
    SPLIT -->|body text| STORE["Sentence store<br/>records with token spans"]
    PRE --> FIELD
    subgraph FIELD["SGFField (fixed size, per cache layer and KV head)"]
        A["anchor<br/>exact, never merged"]
        WL["gist wells<br/>G centroids with mass"]
        RP["recalled pool<br/>exact K/V, this question only"]
        WN["bridge + window<br/>exact recent tokens"]
    end
    SPLIT -->|question| BM["BM25 + multi-hop<br/>select records"]
    STORE --> BM
    BM --> REH["Rehydrate<br/>re-read chosen sentences,<br/>keep their pre-RoPE K/V"]
    REH --> RP
    FIELD --> DEC["Read question,<br/>then greedy decode"]
    DEC --> ANS["Answer"]
```

The model sees at most anchor + wells + recalled + window tokens at any length, so memory does not grow with the document.

## 2. What the cache holds (one layer, one KV head)

```mermaid
flowchart LR
    subgraph L["Read order for one query"]
        direction LR
        A2["anchor<br/>first tokens<br/>exact"] --> W2["gist wells<br/>up to G = 1024<br/>mass-weighted centroids<br/>logit bias from mass"] --> R2["recalled pool<br/>up to R tokens<br/>exact K/V"] --> F2["bridge + window<br/>W = 512 exact<br/>bridge absorbs in<br/>blocks of B = 256"] --> N2["new tokens<br/>causal"]
    end
```

| part | size | exact? | what it is for |
|---|---|---|---|
| anchor | about 88 tokens | yes | system prompt and format; never merged |
| wells | G (default 1024) | no | a summary of everything older |
| recalled pool | R tokens (default 384) | yes | sentences re-read for this question |
| bridge + window | W + B (default 512 + 256) | yes | the most recent tokens |

Keys are stored before RoPE, so positions can be re-assigned. Old text is packed into a fixed position range (frame size S = 4096), so the model never sees a position it was not trained on.

## 3. Absorb and merge (runs after each chunk or decode step)

```mermaid
sequenceDiagram
    participant W as Window / bridge
    participant F as Field (wells)
    participant M as Merge kernel
    W->>F: bridge holds B tokens, absorb them
    F->>F: drop sink tokens (punctuation, template markup)
    F->>F: rest become wells of mass 1
    alt a head holds more than G wells
        F->>M: pairwise merge cost on pre-RoPE keys
        M-->>F: cheapest partner per well
        F->>F: follow merge chains to survivors
        F->>F: mass-weighted centroid of keys, values, positions
    end
    Note over F: attention logits get a bias that grows with well mass
```

Implementation: `SGFField._absorb` and `SGFField._merge_once` in `sgf/caches.py`; the fused CUDA path is in `sgf/cuda_ops.py`.

## 4. Merge metrics

```mermaid
flowchart TD
    Q{"merge metric"} -->|ward default| W1["cost = m_i m_j / (m_i + m_j) x distance squared"]
    Q -->|cosine_inv| C1["cost on unit-normalised keys<br/>with inverse-mass weights"]
    W1 --> W2["merging a single token into a big cluster is cheap,<br/>so rare facts get absorbed"]
    C1 --> C2["rare tokens are protected,<br/>bulk text collapses into a few large wells"]
    C2 --> C3["paired with the parameter-free bias<br/>log(1 + log mass)"]
```

Select with `--merge-metric ward|cosine_inv` and `--bias-mode default|sublinear|recall_sublinear`. The default path is unchanged; everything new is opt-in.

## 5. Recall path (orbital memory)

```mermaid
flowchart TD
    T["Question text"] --> Q1["Content words, IDF weights"]
    S["Sentence records"] --> B["BM25 scores"]
    Q1 --> B
    B --> H["Multi-hop expansion<br/>words of selected records join the query"]
    H --> K["Top k records within the token budget R"]
    K --> RE["Re-prefill: anchor + preceding tokens + record<br/>on the same weights"]
    RE --> KEEP["Keep only the record's own pre-RoPE K/V"]
    KEEP --> POOL["Recalled pool for this turn"]
```

Code: `select` and `select_v2` (`--recall-v2`) in `sgf/orbital.py`.

## 6. Evaluation arms

```mermaid
flowchart LR
    P["Same RULER / LongBench prompt"] --> FULL["full<br/>exact KV, reference"]
    P --> STREAM["stream<br/>sinks + recent window"]
    P --> RAG["rag<br/>BM25 spans + question,<br/>short exact cache"]
    P --> SGF["sgf<br/>field only, no recall"]
    P --> ORB["sgf_orb<br/>field + recall"]
    ORB --> MASK["masked<br/>same cache, wells hidden at read time"]
    P --> CMP["orb_compact<br/>retrieval-only fast path"]
```

`masked` is the causal control: identical anchor, window and recalled tokens, with only the wells removed. The no-document, anchor-only and window-only arms check how much of a score comes from the prompt itself (`results/` and `tools/verify_mechanisms.py`).

## 7. Inference stack

```mermaid
flowchart TD
    M["NBModel<br/>22 layers x 2 loops = 44 cache layers"] --> PK["packed Q/K/V and gate/up projections"]
    PK --> AT["grouped attention with shared masks"]
    AT --> KR["optional NVRTC kernels<br/>Ward reduction, RoPE, fused merge"]
    KR --> Q4["optional W4A16 weights for decode"]
    Q4 --> CG["optional CUDA graph for single-token steps"]
    M --> TP["optional two-GPU tensor parallel prefill<br/>sgf/tp2.py"]
```

Flags are listed in `sgf/run_ruler.py`; the written guide is `reports/inference.md`.

## 8. Experiment pipeline

```mermaid
flowchart LR
    PLAN["plan JSON<br/>kaggle/plans/*.json"] --> BUILD["make_build.py<br/>render job"]
    BUILD --> PRE["kaggle_preflight.py"]
    PRE --> KG["Kaggle T4 x2"]
    PLAN --> CR["colab_runner.py"] --> CO["Colab T4"]
    KG --> J["raw .jsonl per prompt"]
    CO --> J
    J --> AUD["audit_run.py"]
    J --> VER["verify_mechanisms.py<br/>tables rebuilt from raw files"]
    VER --> RUNS["RUNS.md ledger"]
```

Every number in the docs should trace back to a raw `.jsonl` row through this pipeline.
