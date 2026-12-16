"""CPU tests for the D4 fast speculative path: FastNB verify (sgf/decode/engine.py) with the DFlash2 drafter on a fixed
window (sgf/decode/dflash.py, sgf/decode/spec.py). All on tiny random configs, fp32, the torch fallback of FastNB.

Run on the remote CPU box only (not on the Mac):  pytest tests/test_fast_spec.py
Reference = greedy_generate(..., commit_points=...) from sgf/decode/spec.py (the same reference as tests/test_dflash.py).
"""
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pytest
import torch

from sgf.nb_model import NBConfig, NBModel
from sgf.caches import SGFField
from sgf.decode.state import SGFDecode
from sgf.decode.engine import FastNB
from sgf.decode.dflash import DFlash2Config, DFlash2Draft, DraftOut, DraftRunner
from sgf.decode.spec import (fast_greedy_continue, fast_spec_generate, greedy_continue, greedy_generate,
                             prefill_ctx)

TCFG = NBConfig.tiny()                      # hidden 64, 2 layers x 2 loops = 4 cache layers, vocab 512
TARGET_IDS = (1, 2, 3)
DCFG = DFlash2Config(hidden=TCFG.hidden, n_layers=2, n_heads=TCFG.n_heads, n_kv=TCFG.n_kv,
                     head_dim=TCFG.head_dim, inter=128, vocab=TCFG.vocab, eps=TCFG.eps, theta=TCFG.theta,
                     block=8, mask_id=7, conv_k=2, conv_group=16, sel_rank=8, sel_top_k=4,
                     target_layer_ids=TARGET_IDS)
N_NEW = 80
CW = 32                                     # drafter window in the loop tests (sliding happens after 32 rows)


@pytest.fixture(scope="module")
def target():
    return NBModel.from_state_dict(TCFG, NBModel.random_state_dict(TCFG, seed=0), dtype=torch.float32,
                                   devices=("cpu",))


def _prompt(n=12, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, TCFG.vocab, (n,), generator=g).tolist()


def _drafter(seed=1, window=CW):
    d = DFlash2Draft.from_state_dict(DCFG, DFlash2Draft.random_state_dict(DCFG, seed=seed), torch.float32, "cpu")
    if window is not None:
        d.set_window(window)
    return d


def _sgf_cache(model):
    """Same cache as test_dflash's _absorb_cache: W=8, B=4, so greedy commits happen throughout the run."""
    field = SGFField(TCFG, model, anchor_len=0, G=16, W=8, B=4, S=512, chunk=8, sink_ids=(), frame_update="absorb")
    return SGFDecode(field, t_max=8)


def _fast_run(model, prompt, drafter, n, oracle=None, stop=()):
    """Prefill (NBModel on the SGF cache, drafter ctx from the captured layers), then fast_spec_generate on a FastNB
    built from a copy of the model with free_source=True (the original model stays usable for the reference)."""
    dec = _sgf_cache(model)
    dec.auto_absorb = False
    last = prefill_ctx(model, dec, drafter, prompt, TARGET_IDS, ctx_window=CW)
    first = int(last.reshape(-1).argmax())
    fast = FastNB(copy.deepcopy(model), "fp16", free_source=True)
    d = drafter if oracle is None else oracle
    return fast_spec_generate(fast, dec, d, first, len(prompt), n, stop_ids=stop, capture_ids=TARGET_IDS,
                              ctx_window=CW)


class _Oracle:
    """Drafter stand-in proposing the true greedy continuation. corrupt=True makes draft index 2 wrong every 3rd step,
    which gives partial acceptance (acc = 2) and rollback. Context bookkeeping goes to the real drafter."""

    def __init__(self, real, truth, P, corrupt):
        self.real, self.truth, self.P, self.corrupt = real, truth, P, corrupt
        self.calls = 0

    @property
    def seen(self):
        return self.real.seen

    def append_ctx(self, *a, **k):
        self.real.append_ctx(*a, **k)

    def draft(self, anchor, start, emb, lm):
        j = start - self.P
        d = (list(self.truth[j + 1:j + 8]) + [0] * 7)[:7]
        if self.corrupt and self.calls % 3 == 2:
            d[2] = (d[2] + 1) % TCFG.vocab
        self.calls += 1
        return DraftOut(d, None, None, None)


# FastNB ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("quant", ["fp16", "int8"])
def test_free_source_leaves_logits_unchanged(target, quant):
    cfg = target.cfg
    kept, freed_model = copy.deepcopy(target), copy.deepcopy(target)
    f_keep = FastNB(kept, quant)
    f_free = FastNB(freed_model, quant, free_source=True)
    assert freed_model.freed and freed_model.lm_head is None
    assert all(L == {} for L in freed_model.layers)
    assert freed_model.embed is not None and f_free.embed is freed_model.embed
    prompt = torch.tensor(_prompt(n=16, seed=9))
    field = SGFField(cfg, target, anchor_len=4, G=16, W=8, B=4, S=24, chunk=8, frame_update="absorb")
    target.forward(prompt, field, logits="all")
    d1, d2 = SGFDecode(copy.deepcopy(field), t_max=8), SGFDecode(copy.deepcopy(field), t_max=8)
    ids = _prompt(n=30, seed=11)
    for t in ids:
        a = f_keep.step(d1, [t])
        b = f_free.step(d2, [t])
        assert torch.equal(a, b)


def test_fast_greedy_matches_reference(target):
    prompt, N = _prompt(seed=5), 60
    _, st = _fast_run(target, prompt, _drafter(), N)
    want = greedy_generate(target, _sgf_cache(target), prompt, N, commit_points=st["commit_points"])
    dec = _sgf_cache(target)
    dec.auto_absorb = False
    first = int(target.forward(torch.tensor(prompt), dec, logits="last").reshape(-1).argmax())
    fast = FastNB(copy.deepcopy(target), "fp16", free_source=True)
    got = fast_greedy_continue(fast, dec, first, N, commit_points=st["commit_points"])
    assert got == want


def test_eager_continue_matches_greedy_generate(target):
    """greedy_continue (the bench's reference after a field prefill) equals greedy_generate when prefilled alike."""
    prompt, N = _prompt(seed=6), 50
    want_dec = _sgf_cache(target)
    want = greedy_generate(target, want_dec, prompt, N, commit_points=[len(prompt) + 5, len(prompt) + 20])
    dec = _sgf_cache(target)
    dec.auto_absorb = False
    first = int(target.forward(torch.tensor(prompt), dec, logits="last").reshape(-1).argmax())
    got = greedy_continue(target, dec, first, N, commit_points=[len(prompt) + 5, len(prompt) + 20])
    assert got == want


# speculative loop ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["random", "perfect", "corrupt"])
def test_fast_spec_is_lossless_with_absorbs(target, mode):
    prompt = _prompt()
    if mode == "random":
        out, st = _fast_run(target, prompt, _drafter(), N_NEW)
    else:
        # the oracle proposes the greedy continuation of a first run's schedule; where the schedules diverge the
        # acceptance is partial, which still exercises accept, reject and rollback
        _, st1 = _fast_run(target, prompt, _drafter(), N_NEW)
        truth = greedy_generate(target, _sgf_cache(target), prompt, N_NEW + 8, commit_points=st1["commit_points"])
        real = _drafter()
        oracle = _Oracle(real, truth, len(prompt), corrupt=(mode == "corrupt"))
        out, st = _fast_run(target, prompt, real, N_NEW, oracle=oracle)
        assert sum(st["accepted"]) > 0
    want = greedy_generate(target, _sgf_cache(target), prompt, N_NEW, commit_points=st["commit_points"])
    assert out == want, "fast speculative output differs from greedy with the same commit points"
    assert len(out) == N_NEW
    assert st["absorbs"] >= 5
    assert st["commit_points"] == sorted(set(st["commit_points"]))
    assert st["prefill_tokens"] + sum(st["produced"]) == len(out)
    assert len(st["draft_s"]) == len(st["verify_s"]) == st["steps"] == len(st["produced"])
    assert st["mean_accept_len"] == pytest.approx(sum(st["produced"]) / st["steps"])
    if mode == "corrupt":
        # with absorbs the oracle's truth and the schedule diverge, so the acceptance pattern is coarse: both rejection
        # (rollback of the whole block) and accepted drafts must occur
        assert 0 in st["accepted"] and sum(st["accepted"]) > 0


def test_fast_spec_stop_token_truncates_like_greedy(target):
    prompt = _prompt(seed=4)
    free, st0 = _fast_run(target, prompt, _drafter(), 40)   # same drafter seed: the stop run follows the same path
    stop = (free[10],)
    got, st = _fast_run(target, prompt, _drafter(), 40, stop=stop)
    want = greedy_generate(target, _sgf_cache(target), prompt, 40, stop_ids=stop, commit_points=st["commit_points"])
    assert got == want
    assert got[-1] == stop[0] and len(got) <= 11


# drafter: fixed window == growing cache ------------------------------------------------------------------------------

def _feats_emb_lm(P, seed=7):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(P, DCFG.n_feats, generator=g)
    emb = torch.randn(DCFG.vocab, DCFG.hidden, generator=g) * 0.5
    lm = torch.randn(DCFG.vocab, DCFG.hidden, generator=g) * 0.2
    return feats, emb, lm


def test_drafter_fixed_window_equals_growing_while_short():
    sd = DFlash2Draft.random_state_dict(DCFG, seed=1)
    P = 12
    feats, emb, lm = _feats_emb_lm(P)
    grow = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    grow.append_ctx(feats, torch.arange(P))
    win = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    win.set_window(32)                      # 12 < 32: the window never slides
    win.append_ctx(feats[:5], torch.arange(5))
    win.append_ctx(feats[5:], torch.arange(5, P))
    assert win.n == P and win.seen == P
    want = grow.draft(9, P, emb, lm)
    got = win.draft(9, P, emb, lm)
    assert got.tokens == want.tokens
    assert torch.allclose(got.hidden, want.hidden, atol=1e-5)
    fixed = win.draft_fixed(torch.tensor(9), torch.tensor(P), emb, lm)
    assert fixed.tokens.tolist() == want.tokens
    assert torch.allclose(fixed.hidden.float(), want.hidden, atol=1e-5)
    run = DraftRunner(win, emb, lm, graph=False)
    assert run(9, P) == want.tokens


def test_drafter_sliding_window_equals_growing_trim():
    """window 8 (one verify block) fed in 4-row chunks slides from the third chunk on; growing with ctx_window=8 keeps
    the same newest 8 rows."""
    sd = DFlash2Draft.random_state_dict(DCFG, seed=2)
    P = 16
    feats, emb, lm = _feats_emb_lm(P, seed=8)
    grow = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    win = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    win.set_window(8)
    for a in range(0, P, 4):
        grow.append_ctx(feats[a:a + 4], torch.arange(a, a + 4), ctx_window=8)
        win.append_ctx(feats[a:a + 4], torch.arange(a, a + 4), ctx_window=8)
    assert grow.n == win.n == 8 and grow.seen == win.seen == P
    want = grow.draft(9, P, emb, lm)
    got = win.draft(9, P, emb, lm)
    assert got.tokens == want.tokens
    assert torch.allclose(got.hidden, want.hidden, atol=1e-5)
    fixed = win.draft_fixed(torch.tensor(9), torch.tensor(P), emb, lm)
    assert fixed.tokens.tolist() == want.tokens


def test_set_window_rejects_late_or_small_windows():
    d = _drafter(window=None)
    with pytest.raises(AssertionError):
        d.set_window(4)                     # smaller than one block
    feats, _, _ = _feats_emb_lm(3)
    d.append_ctx(feats, torch.arange(3))
    with pytest.raises(AssertionError):
        d.set_window(16)                    # after the first append
    with pytest.raises(ValueError):
        DraftRunner(d, None, None)          # growing mode has no fixed-shape draft
