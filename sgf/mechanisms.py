"""Targeted mechanistic experiments (Exp 1: no-doc & prefix coverage; Exp 2: VT causal mechanism
including G-sweep, shuffled-order, shuffled-well-pos, and diverse-essay haystack control;
Exp 3: second-model replication on Qwen2.5-3B-Instruct via HFAdapter).

All experiments use held-out seed=1234, indices 10..19 (matching astra/field a01+a02 byte-for-byte
on Nanbeige4.3-3B), incremental JSONL output, and strict deadline handling.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import random
import statistics
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import torch

from sgf import orbital, ruler_gen
from sgf import run_ruler as rr
from sgf.caches import FullKV, SGFField
from sgf.nb_model import NBModel


def _say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sync(devs: tuple[str, ...]) -> None:
    for d in devs:
        if str(d).startswith("cuda"):
            torch.cuda.synchronize(torch.device(d))


def _ensure_data(data_dir: str) -> None:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    word_path = root / "english_words.json"
    if not word_path.exists() or word_path.stat().st_size < 1000:
        url = ruler_gen._ENGLISH_WORDS_URL.replace(
            "raw.githubusercontent.com", "media.githubusercontent.com/media"
        )
        word_path.write_bytes(ruler_gen._fetch(url))
    ruler_gen.prepare_data(data_dir)


def _stop_ids(tok) -> set[int]:
    ids = set(rr.stop_ids(tok))
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        ids.add(eos)
    elif isinstance(eos, (list, tuple)):
        ids.update(int(x) for x in eos)
    return ids


def _load_model_and_tok(model_path: str, backend: str, device: str):
    tok = rr.load_tokenizer(model_path)
    if backend == "nb":
        m = NBModel.from_pretrained(model_path, dtype=torch.float16, devices=(device,))
        m.pack_projections()
        m.use_cuda_ops = True
        return m, tok
    if backend == "hf":
        from transformers import AutoModelForCausalLM
        from sgf.hf_adapter import HFAdapter

        hf_m = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, trust_remote_code=True
        ).to(device).eval()
        return HFAdapter(hf_m), tok
    raise ValueError(f"unknown backend {backend!r}")


@dataclass
class _OrbOpts:
    recall_v2: bool = True
    k: int = 12
    R: int = 512
    W: int = 512
    recall_neighbors: int = 1
    recall_rel: float = 0.35
    recall_min_idf: float = 0.5
    pre_tokens: int = 64
    rehydrate: str = "joint"
    chunk: int = 512


class MechField(SGFField):
    """SGFField with causal well-masking, well-position shuffling, and fast body-state forking."""

    mask_wells: bool = False

    def _compute_well_bias(self, layers):
        bias = super()._compute_well_bias(layers)
        return torch.full_like(bias, -10000.0) if self.mask_wells else bias

    def fork(self, device: str) -> "MechField":
        if self._in_graph or self._dev or self.r:
            raise ValueError("Only fork a completed body before recall")
        clone = copy.copy(self)
        clone._scratch, clone._inv, clone._dev = {}, {}, {}
        for name in ("ak", "av", "wk", "wv", "wp", "wm", "wsq", "fk", "fv"):
            tensors = getattr(self, name)
            if tensors is not None:
                setattr(clone, name, [v.to(device, copy=True) for v in tensors])
        return clone

    def shuffle_well_positions(self, seed: int) -> None:
        """Randomly permute stored representative positions wp across wells per (layer, head)."""
        if not self.n:
            return
        g = torch.Generator(device="cpu").manual_seed(seed)
        n = self.n
        for cl in range(len(self.wp)):
            H = self.wp[cl].shape[0]
            perms = torch.stack([torch.randperm(n, generator=g) for _ in range(H)]).to(self.wp[cl].device)
            self.wp[cl][:, :n] = self.wp[cl][:, :n].gather(1, perms)

    def well_mass_summary(self, var_token_ranges: list[tuple[int, int]] | None = None) -> dict:
        """Compact summary of well mass distribution and (optionally) masses of wells near VAR lines."""
        if not self.n:
            return {"n_wells": 0}
        n = self.n
        all_m = torch.stack([w[:, :n].float().cpu() for w in self.wm]).reshape(-1)
        out = {
            "n_wells": int(n),
            "frac_mass_eq_1": round(float((all_m <= 1.0 + 1e-6).float().mean()), 4),
            "frac_mass_le_2": round(float((all_m <= 2.0 + 1e-6).float().mean()), 4),
            "median_mass": round(float(all_m.median()), 2),
            "p90_mass": round(float(torch.quantile(all_m, 0.90)), 2),
            "max_mass": round(float(all_m.max()), 2),
        }
        if var_token_ranges:
            all_p = torch.stack([p[:, :n].float().cpu() for p in self.wp]).reshape(-1)
            mask = torch.zeros_like(all_p, dtype=torch.bool)
            for a, b in var_token_ranges:
                mask |= (all_p >= float(a)) & (all_p < float(b))
            n_hit = int(mask.sum().item())
            out["var_rep_wells_frac"] = round(n_hit / max(all_p.numel(), 1), 4)
            if n_hit > 0:
                out["var_rep_median_mass"] = round(float(all_m[mask].median()), 2)
                out["var_rep_frac_mass_eq_1"] = round(float((all_m[mask] <= 1.0 + 1e-6).float().mean()), 4)
        return out


# -------------------------------------------------------------------- VT controls (essay & shuffled)

def _split_vt_shot_and_body(inp: str) -> tuple[str, str, str]:
    """Split a RULER VT input into (icl_prefix, body_lines_block, question_tail).

    RULER VT format:
      [1-shot example ... Answer: ... v1 v2 v3 v4 v5]\n
      Memorize and track ...\n\n
      <body lines separated by \n>\n
      Question: Find all variables ...
    """
    marker = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
    idx = inp.rfind(marker)
    if idx < 0:
        raise ValueError("VT prompt header not found")
    body_start = idx + len(marker)
    q_marker = "\nQuestion: Find all variables"
    q_idx = inp.rfind(q_marker)
    if q_idx < body_start:
        raise ValueError("VT question marker not found")
    return inp[:body_start], inp[body_start:q_idx], inp[q_idx:]


def make_vt_essay(sample: dict, essay_chunks: list[str], seed: int) -> dict:
    """Replace repeating _VT_NOISE filler lines in a VT sample with diverse Paul Graham essay chunks,
    preserving the exact 1-shot example, exact VAR assignment chains, exact relative depths, and outputs."""
    prefix, body, tail = _split_vt_shot_and_body(sample["input"])
    lines = body.split("\n")
    rng = random.Random(seed)
    start = rng.randrange(max(1, len(essay_chunks)))
    ci = start
    new_lines = []
    for ln in lines:
        if "VAR " in ln and "=" in ln:
            new_lines.append(ln)
        else:
            new_lines.append(essay_chunks[ci % len(essay_chunks)])
            ci += 1
    out = dict(sample)
    out["task_variant"] = "vt_essay"
    out["input"] = prefix + "\n".join(new_lines) + tail
    return out


def make_vt_shuffled(sample: dict, seed: int) -> dict:
    """Randomly permute the positions of the VAR assignment lines within the VT body (order control)."""
    prefix, body, tail = _split_vt_shot_and_body(sample["input"])
    lines = body.split("\n")
    var_pos = [i for i, ln in enumerate(lines) if "VAR " in ln and "=" in ln]
    var_lines = [lines[i] for i in var_pos]
    rng = random.Random(seed)
    shuffled = list(var_lines)
    if len(shuffled) > 1:
        # Ensure non-identity permutation when possible
        for _ in range(8):
            rng.shuffle(shuffled)
            if shuffled != var_lines:
                break
    new_lines = list(lines)
    for pos, ln in zip(var_pos, shuffled):
        new_lines[pos] = ln
    out = dict(sample)
    out["task_variant"] = "vt_shuffled"
    out["input"] = prefix + "\n".join(new_lines) + tail
    return out


def build_essay_chunks(data_dir: str, words_per_chunk: int = 18) -> list[str]:
    """Slice Paul Graham essays into ~18-word (~20-token) chunks matching _VT_NOISE's 19-token length."""
    toks = ruler_gen._essay_words(data_dir)
    chunks = [" ".join(toks[i : i + words_per_chunk]) for i in range(0, len(toks) - words_per_chunk, words_per_chunk)]
    return chunks


def _find_var_token_ranges(tok, split_prompt) -> list[tuple[int, int]]:
    """Token ranges of VAR assignment lines inside the test body (for well-mass diagnostics only)."""
    text, ids, offsets, u0, u1, split, t_tail = split_prompt
    user = text[u0:u1]
    marker = "Memorize and track the chain(s) of variable assignment hidden in the following text.\n\n"
    idx = user.rfind(marker)
    if idx < 0:
        return []
    body_start_char = u0 + idx + len(marker)
    recs = orbital.build_store(text, offsets, body_start_char, split)
    return [(r.tok_start, r.tok_end) for r in recs if "VAR " in r.text and "=" in r.text]


# -------------------------------------------------------------------- Coverage & paired decode helpers

def _intervals(selected, anchor: int, end: int) -> list[orbital.Record]:
    out = []
    for rec in sorted(selected, key=lambda r: r.tok_start):
        a, b = max(anchor, rec.tok_start), min(end, rec.tok_end)
        if b <= a:
            continue
        if out and out[-1].tok_end >= a:
            out[-1].tok_end = max(out[-1].tok_end, b)
        else:
            out.append(orbital.Record(a, b, ""))
    return out


def compute_coverage(tok, sample: dict, ids: torch.Tensor, anchor: int, end: int, W: int,
                     spans: list[orbital.Record]) -> dict:
    refs = list(dict.fromkeys(str(r).lower() for r in sample["outputs"]))
    n_ref = max(len(refs), 1)

    def hit_frac(txt: str) -> float:
        low = txt.lower()
        return round(sum(1.0 for r in refs if r in low) / n_ref, 4)

    anc_txt = tok.decode(ids[:anchor].tolist(), skip_special_tokens=False)
    win_txt = tok.decode(ids[max(anchor, end - W) : end].tolist(), skip_special_tokens=False)
    rec_txt = "\n".join(tok.decode(ids[r.tok_start : r.tok_end].tolist(), skip_special_tokens=False) for r in spans)
    body_txt = tok.decode(ids[anchor:end].tolist(), skip_special_tokens=False)
    return {
        "n_refs": len(refs),
        "anchor_cov": hit_frac(anc_txt),
        "window_cov": hit_frac(win_txt),
        "recalled_cov": hit_frac(rec_txt),
        "body_cov": hit_frac(body_txt),
    }


def _decode_and_score(model, tok, cache, logits, max_new: int, stops: set[int], task: str, outputs: list,
                      device: str) -> dict:
    tok_id = int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item())
    gen: list[int] = []
    t0 = time.time()
    while tok_id not in stops:
        gen.append(tok_id)
        if len(gen) >= max_new:
            break
        logits = model.forward(torch.tensor([tok_id], dtype=torch.long), cache)
        tok_id = int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item())
    _sync((device,))
    dt = max(time.time() - t0, 1e-6)
    pred = tok.decode(gen, skip_special_tokens=True)
    sc = ruler_gen.score(task, pred, outputs)
    st = cache.stats()
    return {
        "score": sc,
        "pred": pred,
        "gen_tokens": len(gen),
        "decode_s": round(dt, 3),
        "decode_tok_s": round(len(gen) / dt, 2),
        "resident_bytes": st.get("resident_bytes", 0),
        "allocated_bytes": st.get("allocated_bytes", st.get("resident_bytes", 0)),
    }


def _run_short_fullkv(model, tok, seq_ids: torch.Tensor, max_new: int, stops: set[int], task: str,
                      outputs: list, device: str, chunk: int = 512) -> dict:
    cache = FullKV(model.cfg, model, max_len=len(seq_ids) + max_new + 16, fast_kernels=str(device).startswith("cuda"))
    t0 = time.time()
    logits = rr.prefill(model, cache, seq_ids, chunk)
    _sync((device,))
    pre_s = max(time.time() - t0, 1e-6)
    res = _decode_and_score(model, tok, cache, logits, max_new, stops, task, outputs, device)
    res["input_tokens"] = int(len(seq_ids))
    res["prefill_s"] = round(pre_s, 3)
    return res


def _build_no_doc_prompt(tok, sample: dict) -> torch.Tensor:
    """Minimal prompt with task instruction + question + answer_prefix, NO document body or 1-shot list."""
    task = sample["task"]
    if task == "cwe":
        q = ("Below is a numbered list of words. In these words, some appear more often than others.\n"
             "Question: What are the 10 most common words in the above list?")
    elif task == "fwe":
        q = ("Read the following coded text and track the frequency of each coded word. "
             "Find the three most frequently appeared coded words.\n"
             "Question: Do not provide any explanation. Please ignore the dots '....'. "
             "What are the three most frequently appeared words in the above coded text?")
    else:
        split_at = orbital.split_tail(sample["input"])
        q = sample["input"][split_at:].strip()
    text = rr._template(tok, q) + sample["answer_prefix"]
    return torch.tensor(tok(text, add_special_tokens=False)["input_ids"], dtype=torch.long)


def _run_forked_field_arms(
    model, tok, sample: dict, split_prompt, ids: torch.Tensor, end: int, spans: list[orbital.Record],
    anchor: int, sinks: set[int], stops: set[int], device: str, G: int,
    run_sgf: bool = True, run_orb_cap4: bool = True, run_orb_recsub: bool = False,
    run_masked: bool = False, run_shuf_wp: bool = False, shuf_seed: int = 0,
    var_ranges: list[tuple[int, int]] | None = None,
    W: int = 512, B: int = 256, S: int = 4096, chunk: int = 512,
    merge_metric: str = "ward",
) -> tuple[dict, dict]:
    """Prefill the document body ONCE into MechField(G=G), then fork to run requested arms identically."""
    max_new = int(sample["max_new_tokens"])
    task = sample["task"]
    outputs = sample["outputs"]
    opts = _OrbOpts()

    use_cuda = str(device).startswith("cuda")
    base = MechField(
        model.cfg, model, anchor_len=anchor, G=G, W=W, B=B, S=S, chunk=chunk,
        sink_ids=sinks, R=512, cuda_kernels=use_cuda,
        fast_kernels=use_cuda, ward_fp16=use_cuda, merge_cuda=use_cuda,
        merge_metric=merge_metric,
    )
    t0 = time.time()
    rr.prefill(model, base, ids[:end], chunk, need_logits=False)
    _sync((device,))
    body_s = max(time.time() - t0, 1e-6)
    well_stats = base.well_mass_summary(var_ranges)
    well_stats["body_prefill_s"] = round(body_s, 3)
    well_stats["body_tok_s"] = round(end / body_s, 1)

    ks = vs = None
    if spans and (run_orb_cap4 or run_orb_recsub or run_masked or run_shuf_wp):
        ks, vs = orbital.rehydrate(model, ids, spans, anchor, opts.pre_tokens, joint=True)
        _sync((device,))

    arms: dict[str, dict] = {}
    tail_ids = ids[end:]

    def _eval_fork(name: str, with_recall: bool, cap: float | None, bias_mode: str,
                   mask_wells: bool, shuffle_wp: bool):
        c = base.fork(device)
        c.recall_mass_cap = cap
        c.bias_mode = bias_mode
        c.mask_wells = mask_wells
        if shuffle_wp:
            c.shuffle_well_positions(shuf_seed)
        if with_recall and ks is not None:
            c.set_recalled(ks, vs)
        logits = rr.prefill(model, c, tail_ids, 512)
        arms[name] = _decode_and_score(model, tok, c, logits, max_new, stops, task, outputs, device)
        del c

    if run_sgf:
        _eval_fork("sgf", False, None, "default", False, False)
    if run_orb_cap4:
        _eval_fork("sgf_orb_cap4", True, 4.0, "default", False, False)
    if run_orb_recsub:
        _eval_fork("sgf_orb_recsub", True, None, "recall_sublinear", False, False)
    if run_masked:
        _eval_fork("masked", True, 4.0, "default", True, False)
    if run_shuf_wp:
        _eval_fork("shuffled_wp_cap4", True, 4.0, "default", False, True)
        _eval_fork("shuffled_wp_sgf", False, None, "default", False, True)

    del base, ks, vs
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return arms, well_stats


def _held_samples(tok, data_dir: str, task: str, length: int, n: int = 10, seed: int = 1234) -> list[dict]:
    """Exact held-out split matching astra/field (seed=1234, indices 10..10+n-1)."""
    rows = ruler_gen.generate(task, length, 10 + n, tok, data_dir, seed, rr.overhead_tokens(tok))
    return rows[10 : 10 + n]


def _append_jsonl(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()


# -------------------------------------------------------------------- Experiment 1: No-doc + Prefix coverage

def run_exp1(args) -> None:
    _ensure_data(args.data_dir)
    model, tok = _load_model_and_tok(args.model, args.backend, args.device)
    anchor = rr.anchor_len(tok) + 64
    stops = _stop_ids(tok)
    opts = _OrbOpts()
    _say(f"Exp1 start: model={args.model} anchor={anchor} n={args.n}")

    # 1A: No-doc, anchor-only, and window-only GPU controls on cwe & fwe @ 32K (n=10 held-out)
    for task in ("cwe", "fwe"):
        samples = _held_samples(tok, args.data_dir, task, 32768, args.n, seed=1234)
        for sample in samples:
            sp = rr.orb_split(tok, sample)
            ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
            chosen, _ = rr._select(opts, sp, skip_recent=False)
            spans = _intervals(chosen, anchor, end)
            cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)

            no_doc_ids = _build_no_doc_prompt(tok, sample)
            anc_only_ids = torch.cat([ids[:anchor], ids[end:]])
            win_only_ids = torch.cat([ids[:anchor], ids[max(anchor, end - 512) : end], ids[end:]])

            max_new = int(sample["max_new_tokens"])
            arms = {
                "no_doc": _run_short_fullkv(model, tok, no_doc_ids, max_new, stops, task, sample["outputs"], args.device),
                "anchor_only": _run_short_fullkv(model, tok, anc_only_ids, max_new, stops, task, sample["outputs"], args.device),
                "window_only": _run_short_fullkv(model, tok, win_only_ids, max_new, stops, task, sample["outputs"], args.device),
            }
            row = {
                "exp": "exp1_nodoc", "model": args.model, "task": task, "length": 32768,
                "seed": 1234, "index": sample["index"], "anchor": anchor,
                "prompt_tokens": int(len(ids)), "tail_tokens": int(len(ids) - end),
                "coverage": cov, "arms": arms, "references": sample["outputs"],
            }
            _append_jsonl(args.out, row)
            _say(f"Exp1 {task} #{sample['index']}: cov(anc={cov['anchor_cov']:.2f}, win={cov['window_cov']:.2f}) "
                 f"no_doc={arms['no_doc']['score']:.1f} anc={arms['anchor_only']['score']:.1f} win={arms['window_only']['score']:.1f}")

    # 1B: Offline coverage across 128K cwe, fwe, and 32K/128K vt (no GPU needed)
    for task, length in (("cwe", 131072), ("fwe", 131072), ("vt", 32768), ("vt", 131072)):
        samples = _held_samples(tok, args.data_dir, task, length, args.n, seed=1234)
        for sample in samples:
            sp = rr.orb_split(tok, sample)
            ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
            chosen, _ = rr._select(opts, sp, skip_recent=False)
            spans = _intervals(chosen, anchor, end)
            cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)
            row = {
                "exp": "exp1_coverage", "model": args.model, "task": task, "length": length,
                "seed": 1234, "index": sample["index"], "anchor": anchor,
                "prompt_tokens": int(len(ids)), "coverage": cov, "references": sample["outputs"],
            }
            _append_jsonl(args.out, row)
        _say(f"Exp1 coverage done: {task}@{length} (n={len(samples)})")


# -------------------------------------------------------------------- Experiment 2: VT Mechanism

def run_exp2(args) -> None:
    _ensure_data(args.data_dir)
    model, tok = _load_model_and_tok(args.model, args.backend, args.device)
    anchor = rr.anchor_len(tok) + 64
    sinks = rr.sink_ids(tok)
    stops = _stop_ids(tok)
    opts = _OrbOpts()
    essay_chunks = build_essay_chunks(args.data_dir, words_per_chunk=18)

    t0_all = time.time()
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    lane, n_lanes = int(args.lane), int(args.n_lanes)
    _say(f"Exp2 start: lane={lane}/{n_lanes} lengths={lengths} n={args.n} budget_s={args.budget_s}")

    for length in lengths:
        samples = _held_samples(tok, args.data_dir, "vt", length, args.n, seed=1234)
        g_list = [256, 512, 1024, 2048] if length == 32768 else [512, 1024, 2048]
        for pos_i, sample in enumerate(samples):
            if pos_i % n_lanes != lane:
                continue
            if time.time() - t0_all > args.budget_s:
                _say("Exp2 budget reached; stopping cleanly")
                return
            t_s = time.time()
            sp = rr.orb_split(tok, sample)
            ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
            chosen, _ = rr._select(opts, sp, skip_recent=False)
            spans = _intervals(chosen, anchor, end)
            cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)
            var_ranges = _find_var_token_ranges(tok, sp)

            # 2a: G sweep + masked + shuffled_wp on standard vt_noise
            g_results = {}
            for G in g_list:
                arms, wstats = _run_forked_field_arms(
                    model, tok, sample, sp, ids, end, spans, anchor, sinks, stops, args.device, G=G,
                    run_sgf=True, run_orb_cap4=True, run_orb_recsub=(G == 1024),
                    run_masked=(G == 1024), run_shuf_wp=(G == 1024),
                    shuf_seed=10000 + length + sample["index"], var_ranges=var_ranges,
                )
                g_results[str(G)] = {"arms": arms, "well_stats": wstats}

            # 2b: Shuffled VAR order control (G=1024)
            s_shuf = make_vt_shuffled(sample, seed=20000 + length + sample["index"])
            sp_sh = rr.orb_split(tok, s_shuf)
            ids_sh, end_sh = torch.tensor(sp_sh[1], dtype=torch.long), sp_sh[-1]
            ch_sh, _ = rr._select(opts, sp_sh, skip_recent=False)
            spans_sh = _intervals(ch_sh, anchor, end_sh)
            shuf_arms, shuf_wstats = _run_forked_field_arms(
                model, tok, s_shuf, sp_sh, ids_sh, end_sh, spans_sh, anchor, sinks, stops, args.device, G=1024,
                run_sgf=True, run_orb_cap4=True, run_masked=True,
            )

            # 2c: Diverse Paul Graham essay haystack control (G=1024)
            s_ess = make_vt_essay(sample, essay_chunks, seed=30000 + length + sample["index"])
            sp_es = rr.orb_split(tok, s_ess)
            ids_es, end_es = torch.tensor(sp_es[1], dtype=torch.long), sp_es[-1]
            ch_es, _ = rr._select(opts, sp_es, skip_recent=False)
            spans_es = _intervals(ch_es, anchor, end_es)
            ess_cov = compute_coverage(tok, s_ess, ids_es, anchor, end_es, 512, spans_es)
            ess_var_ranges = _find_var_token_ranges(tok, sp_es)
            ess_arms, ess_wstats = _run_forked_field_arms(
                model, tok, s_ess, sp_es, ids_es, end_es, spans_es, anchor, sinks, stops, args.device, G=1024,
                run_sgf=True, run_orb_cap4=True, run_masked=True, var_ranges=ess_var_ranges,
            )
            # Also pure RAG on vt_essay and vt_noise
            rag_parts_n = [ids[:anchor]] + [ids[r.tok_start : r.tok_end] for r in spans] + [ids[end:]]
            rag_noise = _run_short_fullkv(
                model, tok, torch.cat(rag_parts_n), int(sample["max_new_tokens"]), stops, "vt", sample["outputs"], args.device
            )
            rag_parts_e = [ids_es[:anchor]] + [ids_es[r.tok_start : r.tok_end] for r in spans_es] + [ids_es[end_es:]]
            rag_essay = _run_short_fullkv(
                model, tok, torch.cat(rag_parts_e), int(s_ess["max_new_tokens"]), stops, "vt", s_ess["outputs"], args.device
            )
            ess_arms["rag"] = rag_essay

            row = {
                "exp": "exp2_vt_mech", "model": args.model, "task": "vt", "length": length,
                "seed": 1234, "index": sample["index"], "lane": lane, "anchor": anchor,
                "prompt_tokens_noise": int(len(ids)), "prompt_tokens_essay": int(len(ids_es)),
                "coverage_noise": cov, "coverage_essay": ess_cov,
                "g_sweep": g_results, "rag_noise": rag_noise,
                "vt_shuffled": {"arms": shuf_arms, "well_stats": shuf_wstats},
                "vt_essay": {"arms": ess_arms, "well_stats": ess_wstats},
                "references": sample["outputs"], "elapsed_s": round(time.time() - t_s, 2),
            }
            _append_jsonl(args.out, row)
            g1024 = g_results["1024"]["arms"]
            _say(f"Exp2 L={length} #{sample['index']} ({row['elapsed_s']}s): "
                 f"noise(sgf={g1024['sgf']['score']:.0f}, orb={g1024['sgf_orb_cap4']['score']:.0f}, "
                 f"mask={g1024['masked']['score']:.0f}, shufWP={g1024['shuffled_wp_cap4']['score']:.0f}) "
                 f"shufOrd(sgf={shuf_arms['sgf']['score']:.0f}, orb={shuf_arms['sgf_orb_cap4']['score']:.0f}) "
                 f"essay(sgf={ess_arms['sgf']['score']:.0f}, orb={ess_arms['sgf_orb_cap4']['score']:.0f}, "
                 f"mask={ess_arms['masked']['score']:.0f}, rag={ess_arms['rag']['score']:.0f})")


# -------------------------------------------------------------------- Experiment 3: Second Model (Qwen2.5-3B-Instruct)

def _hf_parity_check(model, tok, device: str) -> dict:
    """Real-weights parity gate on HFAdapter: compare native HF forward vs FullKV vs SGFField (no eviction)."""
    text = ("The quick brown fox jumps over the lazy dog. " * 40).strip()
    ids = torch.tensor(tok(text, add_special_tokens=False)["input_ids"][:256], dtype=torch.long)
    hf_m = model.model
    with torch.no_grad():
        native = hf_m(input_ids=ids.unsqueeze(0).to(device), use_cache=False).logits[0].float().cpu()
        use_cuda = str(device).startswith("cuda")
        full = FullKV(model.cfg, model, max_len=len(ids) + 16, fast_kernels=use_cuda)
        out_full = torch.cat([model.forward(c, full, logits="all").cpu() for c in ids.split(128)], dim=0)
        field = SGFField(model.cfg, model, anchor_len=16, W=512, B=128, G=128, S=1024, R=0, chunk=128,
                         cuda_kernels=use_cuda, fast_kernels=use_cuda, ward_fp16=use_cuda, merge_cuda=use_cuda)
        out_sgf = torch.cat([model.forward(c, field, logits="all").cpu() for c in ids.split(128)], dim=0)

    def _cmp(a, b):
        lpa, lpb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kl = (lpa.exp() * (lpa - lpb)).sum(-1)
        return {
            "max_abs_logit_diff": round(float((a - b).abs().max()), 5),
            "kl_mean": round(float(kl.mean()), 7),
            "top1_agree": round(float((a.argmax(-1) == b.argmax(-1)).float().mean()), 5),
        }

    res = {
        "n_tokens": int(len(ids)),
        "field_n_wells": int(field.n),
        "full_vs_native": _cmp(native, out_full),
        "sgf_vs_native": _cmp(native, out_sgf),
        "sgf_vs_full": _cmp(out_full, out_sgf),
    }
    if res["sgf_vs_native"]["top1_agree"] < 0.98 or res["sgf_vs_full"]["top1_agree"] < 0.99:
        raise RuntimeError(f"HFAdapter parity gate failed: {res}")
    return res


def run_exp3(args) -> None:
    _ensure_data(args.data_dir)
    model, tok = _load_model_and_tok(args.model, "hf", args.device)
    parity = _hf_parity_check(model, tok, args.device)
    _append_jsonl(args.out, {"exp": "exp3_parity_gate", "model": args.model, "parity": parity})
    _say(f"Exp3 real-weights parity gate PASS: {parity}")
    anchor = rr.anchor_len(tok) + 64
    sinks = rr.sink_ids(tok)
    stops = _stop_ids(tok)
    opts = _OrbOpts()
    essay_chunks = build_essay_chunks(args.data_dir, words_per_chunk=18)

    t0_all = time.time()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    _say(f"Exp3 start: model={args.model} anchor={anchor} tasks={tasks} n={args.n} budget_s={args.budget_s}")

    for task_spec in tasks:
        base_task = "vt" if task_spec == "vt_essay" else task_spec
        samples = _held_samples(tok, args.data_dir, base_task, 32768, args.n, seed=1234)
        for sample in samples:
            if time.time() - t0_all > args.budget_s:
                _say("Exp3 budget reached; stopping cleanly")
                return
            t_s = time.time()
            if task_spec == "vt_essay":
                sample = make_vt_essay(sample, essay_chunks, seed=30000 + 32768 + sample["index"])
            sp = rr.orb_split(tok, sample)
            ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
            chosen, _ = rr._select(opts, sp, skip_recent=False)
            spans = _intervals(chosen, anchor, end)
            cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)
            max_new = int(sample["max_new_tokens"])

            # Pure RAG arm
            rag_parts = [ids[:anchor]] + [ids[r.tok_start : r.tok_end] for r in spans] + [ids[end:]]
            rag_res = _run_short_fullkv(
                model, tok, torch.cat(rag_parts), max_new, stops, base_task, sample["outputs"], args.device
            )
            # Paired SGF / sgf_orb_cap4 / sgf_orb_recsub / masked from ONE body prefill
            arms, wstats = _run_forked_field_arms(
                model, tok, sample, sp, ids, end, spans, anchor, sinks, stops, args.device, G=1024,
                run_sgf=True, run_orb_cap4=True, run_orb_recsub=True, run_masked=True,
            )
            arms["rag"] = rag_res
            if base_task in ("cwe", "fwe"):
                no_doc_ids = _build_no_doc_prompt(tok, sample)
                arms["no_doc"] = _run_short_fullkv(model, tok, no_doc_ids, max_new, stops, base_task, sample["outputs"], args.device)

            row = {
                "exp": "exp3_qwen25", "model": args.model, "task": task_spec, "length": 32768,
                "seed": 1234, "index": sample["index"], "anchor": anchor,
                "prompt_tokens": int(len(ids)), "coverage": cov,
                "arms": arms, "well_stats": wstats, "references": sample["outputs"],
                "elapsed_s": round(time.time() - t_s, 2),
            }
            _append_jsonl(args.out, row)
            _say(f"Exp3 {task_spec:8s} #{sample['index']} ({row['elapsed_s']}s): "
                 f"rag={arms['rag']['score']:5.1f} mask={arms['masked']['score']:5.1f} "
                 f"sgf={arms['sgf']['score']:5.1f} orb_c4={arms['sgf_orb_cap4']['score']:5.1f} "
                 f"orb_rs={arms['sgf_orb_recsub']['score']:5.1f}")


def run_exp4(args) -> None:
    """Exp 4: Merge-metric dev/held-out sweep (ward vs l2 vs cosine vs inv_ward vs cosine_inv) on real prose."""
    _ensure_data(args.data_dir)
    model, tok = _load_model_and_tok(args.model, args.backend, args.device)
    if args.backend == "hf":
        parity = _hf_parity_check(model, tok, args.device)
        _append_jsonl(args.out, {"exp": "exp4_parity_gate", "model": args.model, "parity": parity})
        _say(f"Exp4 parity gate PASS: {parity}")
    anchor = rr.anchor_len(tok) + 64
    sinks = rr.sink_ids(tok)
    stops = _stop_ids(tok)
    opts = _OrbOpts()
    essay_chunks = build_essay_chunks(args.data_dir, words_per_chunk=18)

    t0_all = time.time()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    seed = int(args.seed)
    start_idx = int(args.start_idx)
    _say(f"Exp4 start: model={args.model} seed={seed} idx={start_idx}..{start_idx+args.n-1} tasks={tasks} metrics={metrics}")

    for task_spec in tasks:
        base_task = "vt" if task_spec == "vt_essay" else task_spec
        rows_all = ruler_gen.generate(base_task, 32768, start_idx + args.n, tok, args.data_dir, seed, rr.overhead_tokens(tok))
        samples = rows_all[start_idx : start_idx + args.n]
        for sample in samples:
            if time.time() - t0_all > args.budget_s:
                _say("Exp4 budget reached; stopping cleanly")
                return
            t_s = time.time()
            if task_spec == "vt_essay":
                sample = make_vt_essay(sample, essay_chunks, seed=30000 + seed + sample["index"])
            sp = rr.orb_split(tok, sample)
            ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
            chosen, _ = rr._select(opts, sp, skip_recent=False)
            spans = _intervals(chosen, anchor, end)
            cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)
            var_ranges = _find_var_token_ranges(tok, sp) if base_task == "vt" else None

            by_metric = {}
            for mm in metrics:
                arms, wstats = _run_forked_field_arms(
                    model, tok, sample, sp, ids, end, spans, anchor, sinks, stops, args.device, G=1024,
                    run_sgf=True, run_orb_cap4=True, run_orb_recsub=True,
                    run_masked=(mm == metrics[0]), var_ranges=var_ranges, merge_metric=mm,
                )
                by_metric[mm] = {"arms": arms, "well_stats": wstats}

            row = {
                "exp": "exp4_merge_metric", "model": args.model, "task": task_spec, "length": 32768,
                "seed": seed, "index": sample["index"], "anchor": anchor,
                "prompt_tokens": int(len(ids)), "coverage": cov,
                "metrics": by_metric, "references": sample["outputs"],
                "elapsed_s": round(time.time() - t_s, 2),
            }
            _append_jsonl(args.out, row)
            summary = " ".join(f"{m}(sgf={by_metric[m]['arms']['sgf']['score']:.0f},orb={by_metric[m]['arms']['sgf_orb_cap4']['score']:.0f},m1={by_metric[m]['well_stats']['frac_mass_eq_1']:.2f})" for m in metrics)
            _say(f"Exp4 {task_spec:13s} #{sample['index']} ({row['elapsed_s']}s): {summary}")


def run_exp4b(args) -> None:
    """Exp 4b: Test read-time sink-bias softening on cosine_inv (zero extra prefills via fork!) on dev/held-out."""
    _ensure_data(args.data_dir)
    model, tok = _load_model_and_tok(args.model, args.backend, args.device)
    if args.backend == "hf":
        parity = _hf_parity_check(model, tok, args.device)
        _append_jsonl(args.out, {"exp": "exp4b_parity_gate", "model": args.model, "parity": parity})
    anchor = rr.anchor_len(tok) + 64
    sinks = rr.sink_ids(tok)
    stops = _stop_ids(tok)
    opts = _OrbOpts()
    essay_chunks = build_essay_chunks(args.data_dir, words_per_chunk=18)

    t0_all = time.time()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    seed = int(args.seed)
    start_idx = int(args.start_idx)
    length = int(args.lengths.split(",")[0])
    metric = args.metrics.split(",")[0].strip()
    _say(f"Exp4b start: model={args.model} metric={metric} L={length} seed={seed} idx={start_idx}..{start_idx+args.n-1} tasks={tasks}")

    for task_spec in tasks:
        base_task = "vt" if task_spec == "vt_essay" else task_spec
        rows_all = ruler_gen.generate(base_task, length, start_idx + args.n, tok, args.data_dir, seed, rr.overhead_tokens(tok))
        samples = rows_all[start_idx : start_idx + args.n]
        for sample in samples:
            if time.time() - t0_all > args.budget_s:
                _say("Exp4b budget reached; stopping cleanly")
                return
            t_s = time.time()
            if task_spec == "vt_essay":
                sample = make_vt_essay(sample, essay_chunks, seed=30000 + seed + sample["index"])
            sp = rr.orb_split(tok, sample)
            ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
            chosen, _ = rr._select(opts, sp, skip_recent=False)
            spans = _intervals(chosen, anchor, end)
            cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)
            var_ranges = _find_var_token_ranges(tok, sp) if base_task == "vt" else None
            max_new = int(sample["max_new_tokens"])
            use_cuda = str(args.device).startswith("cuda")

            # Prefill ONCE with metric (e.g. cosine_inv) and ONCE with baseline ward (for paired comparison)
            out_arms = {}
            wstats_by_m = {}
            for mm in ("ward", metric):
                base = MechField(
                    model.cfg, model, anchor_len=anchor, G=1024, W=512, B=256, S=4096, chunk=512,
                    sink_ids=sinks, R=512, cuda_kernels=use_cuda,
                    fast_kernels=use_cuda, ward_fp16=use_cuda, merge_cuda=use_cuda, merge_metric=mm,
                )
                t_pre = time.time()
                rr.prefill(model, base, ids[:end], 512, need_logits=False)
                _sync((args.device,))
                ws = base.well_mass_summary(var_ranges)
                ws["body_tok_s"] = round(end / max(time.time() - t_pre, 1e-6), 1)
                wstats_by_m[mm] = ws

                ks = vs = None
                if spans:
                    ks, vs = orbital.rehydrate(model, ids, spans, anchor, opts.pre_tokens, joint=True)
                    _sync((args.device,))
                tail_ids = ids[end:]

                def _fork_eval(key, with_rec, bmode, wcap, rcap, mbias, mask_w=False):
                    c = base.fork(args.device)
                    c.bias_mode = bmode
                    c.well_mass_cap = wcap
                    c.recall_mass_cap = rcap
                    c.mass_bias = mbias
                    c.mask_wells = mask_w
                    if with_rec and ks is not None:
                        c.set_recalled(ks, vs)
                    logits = rr.prefill(model, c, tail_ids, 512)
                    out_arms[key] = _decode_and_score(model, tok, c, logits, max_new, stops, base_task, sample["outputs"], args.device)
                    del c

                if mm == "ward":
                    _fork_eval("ward_sgf", False, "default", None, None, 1.0)
                    _fork_eval("ward_orb_cap4", True, "default", None, 4.0, 1.0)
                    _fork_eval("masked", True, "default", None, 4.0, 1.0, mask_w=True)
                else:
                    # Pure field-only (NO RETRIEVAL!) across sink-bias treatments
                    _fork_eval(f"{mm}_sgf_def", False, "default", None, None, 1.0)
                    _fork_eval(f"{mm}_sgf_sub", False, "sublinear", None, None, 1.0)
                    _fork_eval(f"{mm}_sgf_wcap4", False, "default", 4.0, None, 1.0)
                    _fork_eval(f"{mm}_sgf_bias0", False, "default", None, None, 0.0)
                    # With orbital recall + sink-bias softening
                    _fork_eval(f"{mm}_orb_wcap4", True, "default", 4.0, 4.0, 1.0)
                    _fork_eval(f"{mm}_orb_bias0", True, "default", None, None, 0.0)
                del base, ks, vs
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()

            row = {
                "exp": "exp4b_sink_bias", "model": args.model, "task": task_spec, "length": length,
                "seed": seed, "index": sample["index"], "anchor": anchor, "metric": metric,
                "prompt_tokens": int(len(ids)), "coverage": cov,
                "arms": out_arms, "well_stats": wstats_by_m, "references": sample["outputs"],
                "elapsed_s": round(time.time() - t_s, 2),
            }
            _append_jsonl(args.out, row)
            _say(f"Exp4b {task_spec:15s} #{sample['index']} ({row['elapsed_s']}s): "
                 f"ward_sgf={out_arms['ward_sgf']['score']:5.1f} | "
                 f"ci_def={out_arms[f'{metric}_sgf_def']['score']:5.1f} "
                 f"ci_sub={out_arms[f'{metric}_sgf_sub']['score']:5.1f} "
                 f"ci_wc4={out_arms[f'{metric}_sgf_wcap4']['score']:5.1f} "
                 f"ci_b0={out_arms[f'{metric}_sgf_bias0']['score']:5.1f} | "
                 f"orb: ward={out_arms['ward_orb_cap4']['score']:5.1f} mask={out_arms['masked']['score']:5.1f} "
                 f"ci_b0={out_arms[f'{metric}_orb_bias0']['score']:5.1f}")


def run_exp5(args) -> None:
    """Exp 5: Preregistered held-out cross-model confirmation of dev-locked merge metric + sink-bias treatment."""
    _ensure_data(args.data_dir)
    model, tok = _load_model_and_tok(args.model, args.backend, args.device)
    if args.backend == "hf":
        parity = _hf_parity_check(model, tok, args.device)
        _append_jsonl(args.out, {"exp": "exp5_parity_gate", "model": args.model, "parity": parity})
    anchor = rr.anchor_len(tok) + 64
    sinks = rr.sink_ids(tok)
    stops = _stop_ids(tok)
    opts = _OrbOpts()
    essay_chunks = build_essay_chunks(args.data_dir, words_per_chunk=18)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if r.get("exp") == "exp5_heldout":
                    done.add((r.get("task"), int(r.get("length", 0)), int(r.get("index", -1))))

    t0_all = time.time()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    seed = int(args.seed)
    start_idx = int(args.start_idx)
    lane, n_lanes = int(args.lane), int(args.n_lanes)
    metric = args.metrics.split(",")[0].strip()
    bmode = args.bias_mode
    wcap = args.well_mass_cap
    rcap = args.recall_mass_cap
    mbias = float(args.mass_bias)
    G = int(args.G)
    use_cuda = str(args.device).startswith("cuda")
    _say(f"Exp5 start: model={args.model} backend={args.backend} lane={lane}/{n_lanes} metric={metric} "
         f"bias=({bmode}, wcap={wcap}, rcap={rcap}, mbias={mbias}) G={G} L={lengths} "
         f"seed={seed} idx={start_idx}..{start_idx+args.n-1} tasks={tasks}")

    for length in lengths:
        for task_spec in tasks:
            base_task = "vt" if task_spec == "vt_essay" else task_spec
            rows_all = ruler_gen.generate(base_task, length, start_idx + args.n, tok, args.data_dir, seed, rr.overhead_tokens(tok))
            samples = rows_all[start_idx : start_idx + args.n]
            for pos_i, sample in enumerate(samples):
                if pos_i % n_lanes != lane:
                    continue
                if (task_spec, length, int(sample["index"])) in done:
                    continue
                if time.time() - t0_all > args.budget_s:
                    _say("Exp5 budget reached; stopping cleanly")
                    return
                t_s = time.time()
                if task_spec == "vt_essay":
                    sample = make_vt_essay(sample, essay_chunks, seed=30000 + length + sample["index"])
                sp = rr.orb_split(tok, sample)
                ids, end = torch.tensor(sp[1], dtype=torch.long), sp[-1]
                chosen, _ = rr._select(opts, sp, skip_recent=False)
                spans = _intervals(chosen, anchor, end)
                cov = compute_coverage(tok, sample, ids, anchor, end, 512, spans)
                var_ranges = _find_var_token_ranges(tok, sp) if base_task == "vt" else None
                max_new = int(sample["max_new_tokens"])

                out_arms = {}
                # Pure RAG baseline (BM25 + short FullKV)
                rag_parts = [ids[:anchor]] + [ids[r.tok_start : r.tok_end] for r in spans] + [ids[end:]]
                out_arms["rag"] = _run_short_fullkv(
                    model, tok, torch.cat(rag_parts), max_new, stops, base_task, sample["outputs"], args.device
                )

                wstats_by_m = {}
                cache_by_m = {}
                for mm in ("ward", metric):
                    base = MechField(
                        model.cfg, model, anchor_len=anchor, G=G, W=512, B=256, S=4096, chunk=512,
                        sink_ids=sinks, R=512, cuda_kernels=use_cuda,
                        fast_kernels=use_cuda, ward_fp16=use_cuda, merge_cuda=use_cuda, merge_metric=mm,
                    )
                    t_pre = time.time()
                    rr.prefill(model, base, ids[:end], 512, need_logits=False)
                    _sync((args.device,))
                    ws = base.well_mass_summary(var_ranges)
                    ws["body_tok_s"] = round(end / max(time.time() - t_pre, 1e-6), 1)
                    wstats_by_m[mm] = ws
                    cs = base.stats()
                    cache_by_m[mm] = {
                        "resident_bytes": int(cs.get("resident_bytes", 0)),
                        "allocated_bytes": int(cs.get("allocated_bytes", 0)),
                    }

                    ks = vs = None
                    if spans:
                        ks, vs = orbital.rehydrate(model, ids, spans, anchor, opts.pre_tokens, joint=True)
                        _sync((args.device,))
                    tail_ids = ids[end:]

                    def _fork_eval(key, with_rec, bm, wc, rc, mb, mask_w=False):
                        c = base.fork(args.device)
                        c.bias_mode = bm
                        c.well_mass_cap = wc
                        c.recall_mass_cap = rc
                        c.mass_bias = mb
                        c.mask_wells = mask_w
                        if with_rec and ks is not None:
                            c.set_recalled(ks, vs)
                        logits = rr.prefill(model, c, tail_ids, 512)
                        out_arms[key] = _decode_and_score(model, tok, c, logits, max_new, stops, base_task, sample["outputs"], args.device)
                        del c

                    if mm == "ward":
                        _fork_eval("ward_sgf", False, "default", None, None, 1.0)
                        _fork_eval("ward_orb_cap4", True, "default", None, 4.0, 1.0)
                        _fork_eval("masked", True, "default", None, 4.0, 1.0, mask_w=True)
                    else:
                        _fork_eval(f"{mm}_sgf", False, bmode, wcap, None, mbias)
                        _fork_eval(f"{mm}_orb", True, bmode, wcap, rcap, mbias)
                        # Always record parameter-free sublinear alongside locked bias if distinct (zero extra prefill)
                        if not (bmode == "sublinear" and wcap is None and mbias == 1.0):
                            _fork_eval(f"{mm}_sgf_sub", False, "sublinear", None, None, 1.0)
                            _fork_eval(f"{mm}_orb_sub", True, "sublinear", None, None, 1.0)
                    del base, ks, vs
                    gc.collect()
                    if use_cuda:
                        torch.cuda.empty_cache()

                row = {
                    "exp": "exp5_heldout", "model": args.model, "backend": args.backend,
                    "task": task_spec, "length": length, "seed": seed, "index": int(sample["index"]),
                    "anchor": anchor, "G": G, "metric": metric,
                    "locked_bias": {"bias_mode": bmode, "well_mass_cap": wcap, "recall_mass_cap": rcap, "mass_bias": mbias},
                    "prompt_tokens": int(len(ids)), "coverage": cov,
                    "arms": out_arms, "well_stats": wstats_by_m, "cache": cache_by_m,
                    "references": sample["outputs"], "elapsed_s": round(time.time() - t_s, 2),
                }
                _append_jsonl(args.out, row)
                _say(f"Exp5 L={length} {task_spec:15s} #{sample['index']} ({row['elapsed_s']}s): "
                     f"rag={out_arms['rag']['score']:5.1f} mask={out_arms['masked']['score']:5.1f} | "
                     f"ward(sgf={out_arms['ward_sgf']['score']:5.1f},orb={out_arms['ward_orb_cap4']['score']:5.1f}) | "
                     f"{metric}(sgf={out_arms[f'{metric}_sgf']['score']:5.1f},orb={out_arms[f'{metric}_orb']['score']:5.1f})")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Targeted mechanistic experiments for SGF-style cache")
    ap.add_argument("--exp", choices=("exp1", "exp2", "exp3", "exp4", "exp4b", "exp5"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=("nb", "hf"), default="nb")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default="/tmp/ruler_data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--lengths", default="32768,131072")
    ap.add_argument("--tasks", default="vt,vt_essay,cwe,fwe,qa_1,qa_2")
    ap.add_argument("--metrics", default="ward,l2,cosine,inv_ward,cosine_inv")
    ap.add_argument("--G", type=int, default=1024)
    ap.add_argument("--bias-mode", choices=("default", "centered", "sublinear", "recall_sublinear"), default="default")
    ap.add_argument("--well-mass-cap", type=float, default=None)
    ap.add_argument("--recall-mass-cap", type=float, default=None)
    ap.add_argument("--mass-bias", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--n-lanes", type=int, default=1)
    ap.add_argument("--budget-s", type=float, default=7200.0)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.exp == "exp1":
        run_exp1(args)
    elif args.exp == "exp2":
        run_exp2(args)
    elif args.exp == "exp3":
        run_exp3(args)
    elif args.exp == "exp4":
        run_exp4(args)
    elif args.exp == "exp4b":
        run_exp4b(args)
    elif args.exp == "exp5":
        run_exp5(args)


if __name__ == "__main__":
    main()
