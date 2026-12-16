# SGF-style cache on Nanbeige4.3-3B: build spec (v1, 2026-12-13)

Background: `reports/SGF on Nanbeige4.3-3B feasibility.md`. Paper: arXiv 2612.17084 (no code released).
Rule: nothing heavy runs on the Mac (no python/pytest/torch there). Static checks only (`python3 -m py_compile`).
Tests run on InstaBox (CPU, small) and real runs on Kaggle (T4x2).

## Files

| File | Owner | What |
|---|---|---|
| `sgf/nb_model.py` | Opus | Own Nanbeige4.3 forward (loads safetensors, no trust_remote_code). Cache does RoPE + attention. |
| `sgf/caches.py` | Opus | `FullKV`, `Streaming`, `SGFField` caches with one interface. |
| `sgf/orbital.py` | Opus (later) | Orbital memory v0: sentence store, BM25 select, KV rehydration. |
| `sgf/ruler_gen.py` | Haiku | Port of NVIDIA/RULER synthetic generator (13 tasks). |
| `sgf/run_ruler.py` | Haiku | Harness: generate -> prompt -> prefill/decode with a cache arm -> score -> jsonl. |
| `kaggle/sgf_nb/sgf_nb.py` + `kernel-metadata.json` | Haiku | Kaggle job (T4x2, internet on). |
| `tests/test_sgf.py` | Haiku | CPU tests with a tiny random config. |

## Model facts (config.json, measured)

hidden 3072, 22 physical layers, `num_loops=2` -> 44 cache layers (`cache_layer = loop*22 + layer`), 48 q heads,
8 kv heads (q head h uses kv head h // 6), head_dim 128, intermediate 10752 (SwiGLU: down(silu(gate(x)) * up(x))),
RMSNorm eps 1e-5 (computed in fp32, cast back, then times weight), rope_theta 1.2e8, rotate-half RoPE
(`inv_freq = 1/theta^(arange(0,128,2)/128)`, `emb = cat(freqs, freqs)`), vocab 166144, untied lm_head,
no attention bias, no qk-norm, no embedding scale. Final `model.norm` is applied after EVERY loop
(`skip_loop_final_norm=false`), so loop 2 starts from norm(loop-1 output); logits = lm_head(norm(loop-2 output)).
Weight names: `model.embed_tokens.weight`, `model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`,
`model.layers.{i}.self_attn.{q,k,v,o}_proj.weight`, `model.layers.{i}.mlp.{gate,up,down}_proj.weight`,
`model.norm.weight`, `lm_head.weight`. Chat template: `tokenizer.apply_chat_template(msgs, add_generation_prompt=True,
enable_thinking=False)`. EOS id 166101.

## Interfaces

```python
# sgf/nb_model.py
class NBConfig:  # dataclass; NBConfig.from_json(path) or NBConfig.tiny() for tests
    hidden=3072; n_layers=22; n_loops=2; n_heads=48; n_kv=8; head_dim=128; inter=10752; vocab=166144
    eps=1e-5; theta=1.2e8
class NBModel:
    @classmethod
    def from_pretrained(cls, path, dtype=torch.float16, devices=("cuda:0",)) -> "NBModel"
    @classmethod
    def from_state_dict(cls, cfg, sd, dtype=torch.float32, devices=("cpu",)) -> "NBModel"
    def forward(self, ids: LongTensor[T], cache, logits="last") -> FloatTensor  # [1,V] or [T,V] if logits="all"
    def layer_device(self, cache_layer:int) -> torch.device
# sgf/caches.py  (all caches)
class Cache:
    def __init__(self, cfg, model, **kw)       # allocates per cache layer on model.layer_device(cl)
    def begin(self, ids: LongTensor[T])        # called once before each forward with the new token ids
    def attend(self, cl:int, q, k, v) -> out   # q [T,48,128], k/v [T,8,128] pre-RoPE -> out [T,48*128]
    def end(self)                              # called once after each forward (commit, absorb, merge)
    def stats(self) -> dict                    # {"tokens_seen", "resident_bytes", "slots", ...}
FullKV(cfg, model, max_len)                    # exact, true positions; reference arm
Streaming(cfg, model, n_sink=4, window=W)      # sinks + recent window, positions re-packed contiguously
SGFField(cfg, model, anchor_len, G=1024, W=512, B=256, S=4096, chunk=512, sink_ids=set(), lossless_check=False)
```

Runner loop (same for every arm):
```python
cache = Arm(...)
for chunk in split(prompt_ids, 512): logits = model.forward(chunk, cache)     # prefill
for t in range(max_new): tok = argmax(logits); stop on EOS; logits = model.forward(tensor([tok]), cache)
```

## RULER (port of NVIDIA/RULER, Apache-2.0)

13 tasks: niah_single_1/2/3, niah_multikey_1/2/3, niah_multivalue, niah_multiquery, vt, cwe, fwe, qa_1 (SQuAD),
qa_2 (HotpotQA). Use RULER's own templates, answer prefixes, tokens_to_generate, task configs (synthetic.yaml)
and metrics (string_match_all for niah/vt/cwe/fwe, string_match_part for qa; both case-insensitive, x100).
Prompt = chat template (enable_thinking=False) around the RULER input as one user message, then the RULER
answer_prefix appended after the generation prompt (assistant text prefilled). Greedy decoding.
