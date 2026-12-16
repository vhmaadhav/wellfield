"""Greedy speculative decoding with the DFlash2 drafter (step D3). Lossless: the output equals greedy decode token for token.

Per verify step (block = 8 rows): the drafter proposes 7 tokens from [anchor, MASK x7]; one target forward on
[anchor, d1..d7] (capturing the residual at capture_ids) gives the target's argmax at every row. The longest prefix with
d_{j+1} == posterior_j is accepted (acc tokens). Rows 0..acc (anchor + accepted) stay in the target cache, the other
7 - acc rows are rolled back, the bonus token posterior[acc] is emitted and becomes the next anchor. The kept rows'
residuals go to the drafter's ctx cache.

SGF commit schedule: SGFDecode absorbs only in commit(). The spec loop calls commit() once per verify step, after the
rollback, and records the committed count (`seen`) in stats["commit_points"]. The exact reference for it is
greedy_generate(..., commit_points=stats["commit_points"]): plain greedy that commits at the same token counts.

Cache contract: forward/begin/attend/end (NBModel.forward). SGFDecode additionally has rollback(n), commit(), seen, f and
auto_absorb (set to False during the loop). FullKV has no rollback method; its length counter `len` is decremented
here (its stale rows are overwritten on the next write).
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import torch

from sgf.caches import FullKV
from sgf.decode.dflash import DFlash2Draft, DraftRunner

DEFAULT_CAPTURE = (1, 10, 22, 32, 40)


def _rollback(cache, n: int) -> None:
    if n <= 0:
        return
    if hasattr(cache, "rollback"):
        cache.rollback(n)
    elif isinstance(cache, FullKV):
        assert cache.len >= n, "FullKV rollback past the start"
        cache.len -= n
    else:
        raise TypeError(f"no rollback for {type(cache).__name__}")


def _feats(model, rows: int, capture_ids, dev) -> torch.Tensor:
    return torch.cat([model.captured[c][:rows].to(dev) for c in capture_ids], dim=-1)


@torch.no_grad()
def greedy_generate(model, cache, prompt_ids, max_new: int, stop_ids=(), commit_points=None) -> list[int]:
    """Plain greedy decode, the reference for the lossless tests. Stops after a stop id (included).

    commit_points None: every token is committed (SGFDecode auto_absorb, as before).
    commit_points given (SGFDecode only): auto_absorb is off and commit() is called exactly when the committed count
    (cache.seen) reaches the next entry, so absorbs happen at the same token counts as in spec_generate.
    """
    stop = set(int(s) for s in stop_ids)
    prompt = torch.as_tensor(prompt_ids, dtype=torch.long).reshape(-1)
    scheduled = commit_points is not None and hasattr(cache, "commit")
    pts = [int(p) for p in commit_points] if commit_points is not None else []
    had_absorb = hasattr(cache, "auto_absorb")
    if scheduled and had_absorb:
        saved_absorb = cache.auto_absorb
        cache.auto_absorb = False
    k = 0

    def _after_forward():
        nonlocal k
        if scheduled and k < len(pts) and cache.seen >= pts[k]:
            assert cache.seen == pts[k], f"commit point {pts[k]} skipped (seen={cache.seen})"
            cache.commit()
            k += 1

    try:
        logits = model.forward(prompt, cache, logits="last")
        _after_forward()
        out = [int(logits.reshape(-1).argmax())]
        while len(out) < max_new and out[-1] not in stop:
            logits = model.forward(torch.tensor([out[-1]], dtype=torch.long), cache, logits="last")
            _after_forward()
            out.append(int(logits.reshape(-1).argmax()))
    finally:
        if scheduled and had_absorb:
            cache.auto_absorb = saved_absorb
    return out


@torch.no_grad()
def spec_generate(model, cache, drafter, prompt_ids, max_new: int, stop_ids=(),
                  capture_ids=DEFAULT_CAPTURE, ctx_window: int | None = None):
    """Returns (generated_ids, stats). generated = 1 prefill token + the tokens of each verify step.

    stats: steps (verify forwards), produced (per step, tokens emitted), accepted (per step, drafts accepted, 0..7),
    mean_accept_len (= sum(produced) / steps, counts the bonus token), prefill_tokens (= 1),
    commit_points (committed count at each commit() call; SGFDecode only), absorbs (absorbs that actually ran).
    """
    cap = tuple(capture_ids)
    stop = set(int(s) for s in stop_ids)
    prompt = torch.as_tensor(prompt_ids, dtype=torch.long).reshape(-1)
    P = int(prompt.numel())
    dev = drafter.dev
    has_commit = hasattr(cache, "commit")
    has_fifo = hasattr(cache, "f")
    had_absorb = hasattr(cache, "auto_absorb")
    if had_absorb:
        saved_absorb = cache.auto_absorb
        cache.auto_absorb = False
    commit_points, absorbs = [], 0
    try:
        logits = model.forward(prompt, cache, logits="last", capture=cap)
        drafter.append_ctx(_feats(model, P, cap, dev), torch.arange(P), ctx_window=ctx_window)
        anchor = int(logits.reshape(-1).argmax())
        out = [anchor]
        produced, accepted = [], []
        n_commit = P                      # tokens in the target cache (= drafter start position)
        done = anchor in stop
        while not done and len(out) < max_new:
            d = drafter.draft(anchor, n_commit, model.embed, model.lm_head).tokens
            block = [anchor] + list(d)
            f_pre = cache.f if has_fifo else None
            logits = model.forward(torch.tensor(block, dtype=torch.long), cache, logits="all", capture=cap)
            if has_fifo:
                # no absorb inside the verify forward, so the rollback below cannot cross one
                assert cache.f == f_pre + len(block), "absorb inside a verify step would be crossed by rollback"
            post = logits.argmax(-1).tolist()
            acc = 0
            while acc < len(d) and d[acc] == post[acc]:
                acc += 1
            bonus = post[acc]
            _rollback(cache, len(d) - acc)
            if has_commit:
                commit_points.append(int(cache.seen))
                f_before = cache.f
                cache.commit()
                absorbs += int(cache.f < f_before)
            keep = acc + 1
            drafter.append_ctx(_feats(model, keep, cap, dev), torch.arange(n_commit, n_commit + keep),
                               ctx_window=ctx_window)
            n_commit += keep
            new = list(d[:acc]) + [bonus]
            new = new[: max_new - len(out)]
            for j, t in enumerate(new):
                if t in stop:
                    new = new[: j + 1]
                    done = True
                    break
            out += new
            produced.append(len(new))
            accepted.append(acc)
            anchor = bonus
    finally:
        if had_absorb:
            cache.auto_absorb = saved_absorb
    steps = len(produced)
    stats = {"steps": steps, "produced": produced, "accepted": accepted, "prefill_tokens": 1,
             "mean_accept_len": (sum(produced) / steps) if steps else 0.0,
             "commit_points": commit_points, "absorbs": absorbs}
    return out, stats


# D4: fast path (FastNB verify, drafter on fixed window) ----------------------------------------------------------------

@torch.no_grad()
def prefill_ctx(model, cache, drafter, prompt_ids, capture_ids=DEFAULT_CAPTURE, ctx_window=None, chunk=512):
    """Prompt through the NBModel path in `chunk` pieces, appending the drafter ctx rows of every chunk. Returns the
    logits of the last prompt token [1, vocab]. Works with any cache (SGFField for the bench's field prefill, SGFDecode
    with auto_absorb off for a prefill that matches greedy_generate exactly)."""
    cap = tuple(capture_ids)
    prompt = torch.as_tensor(prompt_ids, dtype=torch.long).reshape(-1)
    P, dev, logits, pos = int(prompt.numel()), drafter.dev, None, 0
    while pos < P:
        ids = prompt[pos:pos + chunk]
        n = int(ids.numel())
        logits = model.forward(ids, cache, logits="last", capture=cap)
        drafter.append_ctx(_feats(model, n, cap, dev), torch.arange(pos, pos + n), ctx_window=ctx_window)
        pos += n
    return logits


def _greedy_continue(step, cache, first: int, max_new: int, stop, commit_points):
    """Greedy tokens after the prefill: step(token) runs one forward and returns the argmax. Commits follow the same
    schedule as greedy_generate (commit() when the committed count reaches the next commit point). cache.auto_absorb
    must be off (the caller restores it)."""
    pts = [int(p) for p in commit_points] if commit_points is not None else []
    k, out = 0, [int(first)]
    while len(out) < max_new and out[-1] not in stop:
        nxt = step(out[-1])
        if k < len(pts) and cache.seen >= pts[k]:
            assert cache.seen == pts[k], f"commit point {pts[k]} skipped (seen={cache.seen})"
            cache.commit()
            k += 1
        out.append(nxt)
    return out


@torch.no_grad()
def greedy_continue(model, cache, first_token: int, max_new: int, stop_ids=(), commit_points=None) -> list[int]:
    """Eager reference for a state that is already prefilled (the bench's field prefill): greedy_generate without the
    prefill, same commit schedule. Returns the tokens starting with first_token."""
    stop = set(int(s) for s in stop_ids)
    had_absorb = hasattr(cache, "auto_absorb")
    saved = cache.auto_absorb if had_absorb else None
    if had_absorb:
        cache.auto_absorb = False

    def step(tok):
        lg = model.forward(torch.tensor([tok], dtype=torch.long), cache, logits="last")
        return int(lg.reshape(-1).argmax())
    try:
        return _greedy_continue(step, cache, first_token, max_new, stop, commit_points if had_absorb else None)
    finally:
        if had_absorb:
            cache.auto_absorb = saved


@torch.no_grad()
def fast_greedy_continue(fast, dec, first_token: int, max_new: int, stop_ids=(), commit_points=None,
                         graph: bool = False) -> list[int]:
    """FastNB T=1 greedy with the same commit schedule (the plain fast baseline and the lossless check's second arm)."""
    stop = set(int(s) for s in stop_ids)
    saved = dec.auto_absorb
    dec.auto_absorb = False

    def step(tok):
        return int(fast.step(dec, [tok], graph=graph)[0].argmax())
    try:
        return _greedy_continue(step, dec, first_token, max_new, stop, commit_points)
    finally:
        dec.auto_absorb = saved


class _Spans:
    """Per-step timing of named spans: CUDA events on a GPU (read after one synchronize), perf_counter otherwise."""

    def __init__(self, dev: torch.device):
        self.cuda = dev.type == "cuda"
        self.rec: dict = {}

    @contextmanager
    def span(self, name: str):
        if self.cuda:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            yield
            b.record()
            self.rec.setdefault(name, []).append((a, b))
        else:
            t0 = time.perf_counter()
            yield
            self.rec.setdefault(name, []).append((t0, time.perf_counter()))

    def seconds(self, name: str) -> list:
        items = self.rec.get(name, [])
        if self.cuda and items:
            torch.cuda.synchronize()
            return [a.elapsed_time(b) / 1000.0 for a, b in items]
        return [t1 - t0 for t0, t1 in items]


@torch.no_grad()
def fast_spec_generate(fast, dec, drafter, first_token: int, n_prompt: int, max_new: int, stop_ids=(),
                       capture_ids=DEFAULT_CAPTURE, ctx_window: int = 4096, graph: bool = False):
    """Greedy speculative decoding on the FastNB engine. Same algorithm, commit and rollback rules as spec_generate
    (lossless: output == greedy_generate(..., commit_points=stats["commit_points"]) token for token).

    Precondition (the caller prefills): dec (SGFDecode, t_max >= 8) holds the n_prompt prompt tokens and the drafter
    holds the matching ctx rows (prefill_ctx); first_token is the argmax of the prefill's last logits.
    drafter: DFlash2Draft in window mode (set_window(ctx_window)), or any object with draft/append_ctx/seen.
    graph: CUDA graphs for the verify step (T=8) and the drafter (GPU only).

    Returns (tokens, stats): stats has steps, produced, accepted, mean_accept_len, commit_points, absorbs, graph, and
    per step draft_s / verify_s (seconds: CUDA events on GPU, perf_counter on CPU)."""
    cap = tuple(capture_ids)
    stop = set(int(s) for s in stop_ids)
    assert dec.t_max >= 8 and fast.t_max >= 8, "fast spec needs an 8-row verify"
    assert dec.seen == n_prompt and drafter.seen == n_prompt, "prefill_ctx must leave dec and drafter at n_prompt"
    graph = bool(graph) and fast.dev.type == "cuda"
    if isinstance(drafter, DFlash2Draft):
        assert drafter.window == ctx_window, "drafter must be set_window(ctx_window)"
        runner = DraftRunner(drafter, fast.embed, fast.lm_logits, graph=graph)

        def draft(anchor, start):
            return runner(anchor, start)
    else:
        def draft(anchor, start):
            return drafter.draft(anchor, start, fast.embed, fast.lm_logits).tokens
    spans = _Spans(fast.dev)
    saved_absorb = dec.auto_absorb
    dec.auto_absorb = False
    wall0 = time.perf_counter()
    commit_points, absorbs = [], 0
    produced, accepted = [], []
    anchor = int(first_token)
    out = [anchor]
    n_commit = n_prompt
    done = anchor in stop
    try:
        while not done and len(out) < max_new:
            with spans.span("draft"):
                d = list(draft(anchor, n_commit))
            block = [anchor] + d
            f_pre = dec.f
            with spans.span("verify"):
                logits, caps = fast.step(dec, block, capture=cap, graph=graph)
                post = logits.argmax(-1).tolist()
            assert dec.f == f_pre + len(block), "absorb inside a verify step would be crossed by rollback"
            acc = 0
            while acc < len(d) and d[acc] == post[acc]:
                acc += 1
            bonus = post[acc]
            _rollback(dec, len(d) - acc)
            commit_points.append(int(dec.seen))
            f_before = dec.f
            dec.commit()
            absorbs += int(dec.f < f_before)
            keep = acc + 1
            feats = torch.cat([c[:keep] for c in caps], dim=-1)   # residuals of the kept rows, all captured layers
            drafter.append_ctx(feats, torch.arange(n_commit, n_commit + keep), ctx_window=ctx_window)
            n_commit += keep
            new = list(d[:acc]) + [bonus]
            new = new[: max_new - len(out)]
            for j, t in enumerate(new):
                if t in stop:
                    new = new[: j + 1]
                    done = True
                    break
            out += new
            produced.append(len(new))
            accepted.append(acc)
            anchor = bonus
    finally:
        dec.auto_absorb = saved_absorb
    wall = time.perf_counter() - wall0
    steps = len(produced)
    stats = {"steps": steps, "produced": produced, "accepted": accepted, "prefill_tokens": 1,
             "mean_accept_len": (sum(produced) / steps) if steps else 0.0,
             "commit_points": commit_points, "absorbs": absorbs, "graph": graph, "wall_s": wall,
             "draft_s": spans.seconds("draft"), "verify_s": spans.seconds("verify")}
    return out, stats
