"""CPU tests: SGFDecode (sgf/decode/state.py) must give the same logits as SGFField(frame_update="absorb").

Run on the remote CPU box only (not on the Mac):  pytest tests/test_decode.py
Reference = SGFField with frame_update="absorb"; SGFDecode is built from a deepcopy of it after prefill.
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


# ---------------------------------------------------------------- helpers

@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = NBConfig.tiny()
    sd = NBModel.random_state_dict(cfg, seed=0)
    model = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",))
    return cfg, sd, model


def _ids(n, cfg, seed, vocab=None):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab or cfg.vocab, (n,), generator=g)


def _field(model, cfg, S, sink_ids=()):
    return SGFField(cfg, model, anchor_len=4, G=16, W=8, B=4, S=S, chunk=8, sink_ids=sink_ids,
                    frame_update="absorb")


@torch.no_grad()
def _prefill(cache, model, ids, sizes):
    pos = 0
    for s in sizes:
        model.forward(ids[pos:pos + s], cache, logits="all")
        pos += s
    assert pos == len(ids)


@torch.no_grad()
def _compare(model, ref, dec, ids, sizes):
    """Feed the same chunks to both caches; compare every chunk's logits. Returns max abs diff."""
    assert sum(sizes) == len(ids)
    worst, pos = 0.0, 0
    for s in sizes:
        chunk = ids[pos:pos + s]
        pos += s
        lr = model.forward(chunk, ref, logits="all")
        ld = model.forward(chunk, dec, logits="all")
        assert torch.isfinite(ld).all(), "SGFDecode produced non-finite logits"
        diff = float((lr - ld).abs().max())
        worst = max(worst, diff)
        assert torch.allclose(lr, ld, atol=1e-4), f"step at token {pos}: max abs diff {diff:.3e}"
    return worst


def _pair(model, cfg, S, prompt_sizes, sink_ids=(), recalled=False, t_max=8, seed=3):
    """Prefill a reference field, optionally attach a recalled pool, and build SGFDecode from a copy."""
    ref = _field(model, cfg, S, sink_ids)
    prompt = _ids(sum(prompt_sizes), cfg, seed=seed)
    _prefill(ref, model, prompt, prompt_sizes)
    if recalled:
        g = torch.Generator().manual_seed(seed + 100)
        ks = [torch.randn(cfg.n_kv, 6, cfg.head_dim, generator=g) * 0.5 for _ in range(cfg.n_cache_layers)]
        vs = [torch.randn(cfg.n_kv, 6, cfg.head_dim, generator=g) * 0.5 for _ in range(cfg.n_cache_layers)]
        ref.set_recalled(ks, vs)
    dec = SGFDecode(copy.deepcopy(ref), t_max=t_max, auto_absorb=True)
    return ref, dec


# ---------------------------------------------------------------- cases

def test_identity_mode_150_single_tokens_across_absorbs(tiny):
    cfg, _, model = tiny
    ref, dec = _pair(model, cfg, S=10**6, prompt_sizes=[6, 6])
    ids = _ids(150, cfg, seed=11)
    worst = _compare(model, ref, dec, ids, [1] * 150)
    assert ref.n > 0 and worst < 1e-4


def test_frame_mode_from_start_150_single_tokens(tiny):
    cfg, _, model = tiny
    ref, dec = _pair(model, cfg, S=24, prompt_sizes=[8, 8, 8, 8])
    assert ref.seen > ref.A + ref.S, "prefill should already be in frame mode for S=24"
    ids = _ids(150, cfg, seed=12)
    _compare(model, ref, dec, ids, [1] * 150)


def test_mode_switch_identity_to_frame_during_decode(tiny):
    cfg, _, model = tiny
    S = 46  # prompt 20 tokens; seen + 1 > A + S = 50 after ~30 decode tokens
    ref, dec = _pair(model, cfg, S=S, prompt_sizes=[10, 10])
    ids = _ids(60, cfg, seed=13)
    _compare(model, ref, dec, ids, [1] * 60)
    assert dec.static_frame is True and dec.seen == ref.seen == 80


def test_recalled_pool_frame_mode(tiny):
    cfg, _, model = tiny
    ref, dec = _pair(model, cfg, S=24, prompt_sizes=[10, 10], recalled=True)
    assert ref.r == 6 and dec.r == 6
    ids = _ids(150, cfg, seed=14)
    _compare(model, ref, dec, ids, [1] * 150)


def test_sink_filtering(tiny):
    cfg, _, model = tiny
    sinks = set(range(0, 40))
    ref, dec = _pair(model, cfg, S=10**6, prompt_sizes=[6, 6], sink_ids=sinks)
    ids = _ids(150, cfg, seed=15, vocab=60)     # ids 0..59: about two thirds of them are sinks
    _compare(model, ref, dec, ids, [1] * 150)
    assert ref.n < 150 // 4, "sink tokens should have been dropped, not kept as wells"


def test_multi_token_steps_t3(tiny):
    cfg, _, model = tiny
    ref, dec = _pair(model, cfg, S=24, prompt_sizes=[3, 3, 3, 3])
    ids = _ids(150, cfg, seed=16)
    _compare(model, ref, dec, ids, [3] * 50)


def test_rollback_then_commit_matches_reference(tiny):
    cfg, _, model = tiny
    ref = _field(model, cfg, S=10**6)
    _prefill(ref, model, _ids(10, cfg, seed=17), [5, 5])      # anchor 4 + fifo 6
    dec = SGFDecode(copy.deepcopy(ref), t_max=8, auto_absorb=False)
    a = _ids(5, cfg, seed=18)
    ld5 = model.forward(a, dec, logits="all")                 # fifo 6 -> 11, no absorb (auto off)
    lr2 = model.forward(a[:2], ref, logits="all")           # reference: fifo 6 -> 8
    assert torch.allclose(ld5[:2], lr2, atol=1e-4)
    dec.rollback(3)                                           # fifo back to 8
    b = a[2:]
    ld3 = model.forward(b, dec, logits="all")                 # fifo 8 -> 11
    lr3 = model.forward(b, ref, logits="all")                 # reference: fifo 8 -> 11
    assert torch.allclose(ld3, lr3, atol=1e-4)
    dec.commit()                                              # 11 - 8 = 3 < B: no absorb, as in the reference
    assert dec.f == ref.f == 11 and dec.seen == ref.seen == 15
    # keep going one token at a time with commit() after each step, so absorbs happen on the same steps
    ids = _ids(20, cfg, seed=19)
    for t in range(20):
        lr = model.forward(ids[t:t + 1], ref, logits="all")
        ld = model.forward(ids[t:t + 1], dec, logits="all")
        assert torch.allclose(lr, ld, atol=1e-4), f"post-commit step {t}"
        dec.commit()
