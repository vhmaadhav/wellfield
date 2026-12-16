"""CPU tests for sgf/nb_model.py and sgf/caches.py on a tiny random config.

Run on the remote CPU box only (not on the Mac):  pytest tests/test_sgf.py
Code is written against the interfaces in sgf/SPEC.md.
"""
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pytest
import torch
import torch.nn.functional as F

from sgf.nb_model import NBConfig, NBModel
from sgf.caches import FullKV, Streaming, SGFField, rope, unrope, frame_positions


# ---------------------------------------------------------------- helpers

@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = NBConfig.tiny()
    sd = NBModel.random_state_dict(cfg, seed=0)
    model = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",))
    return cfg, sd, model


def _ids(n, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab, (n,), generator=g)


@torch.no_grad()
def _run(cache, model, ids, sizes):
    """Feed ids through the model in chunks of the given sizes; return concatenated [T, V] logits."""
    assert sum(sizes) == len(ids)
    outs, pos = [], 0
    for s in sizes:
        outs.append(model.forward(ids[pos:pos + s], cache, logits="all"))
        pos += s
    return torch.cat(outs, dim=0)


def _rmsnorm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w.float()


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


@torch.no_grad()
def _ref_forward(cfg, sd, ids):
    """Plain-torch reference forward (no cache), straight from the state dict."""
    W = {k: v.float() for k, v in sd.items()}
    T = ids.shape[0]
    d = cfg.head_dim
    group = cfg.n_heads // cfg.n_kv
    inv = 1.0 / cfg.theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    freqs = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[:, None, :]  # [T, 1, d]
    sin = emb.sin()[:, None, :]
    causal = torch.ones(T, T, dtype=torch.bool).triu(1)

    h = W["model.embed_tokens.weight"][ids]
    for _ in range(cfg.n_loops):
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            x = _rmsnorm(h, W[p + "input_layernorm.weight"], cfg.eps)
            q = (x @ W[p + "self_attn.q_proj.weight"].T).view(T, cfg.n_heads, d)
            k = (x @ W[p + "self_attn.k_proj.weight"].T).view(T, cfg.n_kv, d)
            v = (x @ W[p + "self_attn.v_proj.weight"].T).view(T, cfg.n_kv, d)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            # GQA: q head h reads kv head h // group
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
            scores = scores.masked_fill(causal, float("-inf"))
            att = scores.softmax(dim=-1)
            o = torch.einsum("hqk,khd->qhd", att, v).reshape(T, cfg.n_heads * d)
            h = h + o @ W[p + "self_attn.o_proj.weight"].T
            x = _rmsnorm(h, W[p + "post_attention_layernorm.weight"], cfg.eps)
            g = x @ W[p + "mlp.gate_proj.weight"].T
            u = x @ W[p + "mlp.up_proj.weight"].T
            h = h + (F.silu(g) * u) @ W[p + "mlp.down_proj.weight"].T
        h = _rmsnorm(h, W["model.norm.weight"], cfg.eps)  # final norm after EVERY loop
    return h @ W["lm_head.weight"].T


# ---------------------------------------------------------------- 1. rope

def test_rope_roundtrip_identity_and_composition():
    torch.manual_seed(0)
    x = torch.randn(3, 5, 7, 16)
    pos_frac = torch.rand(3, 5, 7) * 100.0
    pos_int = torch.randint(0, 1000, (3, 5, 7)).float()
    pos_big = torch.rand(3, 5, 7) * 1e5

    for pos in (pos_frac, pos_int, pos_big):
        back = unrope(rope(x, pos, 1e4), pos, 1e4)
        assert torch.allclose(back, x, atol=1e-5), (pos.max().item(),)

    # pos = 0 is the identity
    assert torch.allclose(rope(x, torch.zeros(3, 5, 7), 1e4), x, atol=1e-6)

    # composition: rope(rope(x, a), b) == rope(x, a + b)
    a = torch.rand(3, 5, 7) * 50.0
    b = torch.rand(3, 5, 7) * 50.0
    lhs = rope(rope(x, a, 1e4), b, 1e4)
    rhs = rope(x, a + b, 1e4)
    assert torch.allclose(lhs, rhs, atol=1e-4)


# ---------------------------------------------------------------- 2. naive reference

def test_full_kv_matches_naive_reference(tiny):
    cfg, sd, model = tiny
    ids = _ids(37, cfg, seed=1)
    ref = _ref_forward(cfg, sd, ids)
    cache = FullKV(cfg, model, max_len=64)
    got = _run(cache, model, ids, [37])
    assert got.shape == (37, cfg.vocab)
    assert torch.allclose(got, ref, atol=1e-4, rtol=0)


# ---------------------------------------------------------------- 3. chunking

def test_chunked_prefill_then_decode_matches_full_forward(tiny):
    cfg, _, model = tiny
    ids = _ids(43, cfg, seed=2)
    full = _run(FullKV(cfg, model, max_len=64), model, ids, [43])
    chunked = _run(FullKV(cfg, model, max_len=64), model, ids, [16, 16, 5, 1, 1, 1, 1, 1, 1])
    assert chunked.shape == full.shape == (43, cfg.vocab)
    assert torch.allclose(chunked, full, atol=1e-4, rtol=0)


# ---------------------------------------------------------------- 4. lossless SGF

def test_sgf_lossless_equals_full_kv(tiny):
    cfg, _, model = tiny
    ids = _ids(43, cfg, seed=3)
    sizes = [16, 16, 5, 1, 1, 1, 1, 1, 1]
    ref = _run(FullKV(cfg, model, max_len=64), model, ids, sizes)
    cache = SGFField(cfg, model, anchor_len=4, G=10**6, W=8, B=4, S=10**7,
                     chunk=16, sink_ids=set())
    got = _run(cache, model, ids, sizes)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-4, rtol=0)


# ---------------------------------------------------------------- 5. bounded memory

def _check_mass(st, cfg, seen):
    wm = torch.as_tensor(st["well_mass"], dtype=torch.float32)
    assert wm.shape == (cfg.n_layers * cfg.n_loops, cfg.n_kv)
    # Per cache layer, every kv head carries the same absorbed mass.
    assert torch.allclose(wm, wm[:, :1].expand_as(wm), atol=1e-3)
    m = wm[:, 0]
    # Mass is read as a token count: integer-valued and within the window-derived bounds.
    assert bool(((m - m.round()).abs() < 1e-3).all())
    lo, hi = seen - 4 - 12 - 8, seen - 4  # anchor 4, window 8 + bridge 4, plus one chunk of slack
    assert bool(((m >= lo - 1e-3) & (m <= hi + 1e-3)).all()), (m.min().item(), m.max().item(), lo, hi)
    if "window" in st and "bridge" in st:
        occ = torch.as_tensor(st["window"], dtype=torch.float32) + torch.as_tensor(st["bridge"], dtype=torch.float32)
        exact = (seen - 4 - occ).reshape(-1)
        assert torch.allclose(m, torch.broadcast_to(exact, m.shape), atol=1e-3)


def test_sgf_bounded_memory_and_mass(tiny):
    cfg, _, model = tiny
    stats = {}
    for n, seed in ((200, 5), (400, 6)):
        cache = SGFField(cfg, model, anchor_len=4, G=16, W=8, B=4, S=64, chunk=8)
        logits = _run(cache, model, _ids(n, cfg, seed=seed), [8] * (n // 8))
        assert torch.isfinite(logits).all()
        st = cache.stats()
        assert st["tokens_seen"] == n
        assert st["wells"] == 16
        _check_mass(st, cfg, n)
        stats[n] = st
    assert stats[200]["resident_bytes"] == stats[400]["resident_bytes"]


# ---------------------------------------------------------------- 6. streaming

def test_streaming_slots_bounded(tiny):
    cfg, _, model = tiny
    cache = Streaming(cfg, model, n_sink=4, window=10)
    logits = _run(cache, model, _ids(100, cfg, seed=7), [10] * 10)
    assert torch.isfinite(logits).all()
    assert cache.stats()["slots"] <= 14


# ---------------------------------------------------------------- 7. frame positions

def test_frame_positions_bounded_and_monotone():
    torch.manual_seed(0)
    H, n, L = 3, 50, 10000
    g_far, g_near, wb = 4, 500, 24
    tol = 1e-4
    p = torch.rand(H, n) * L  # true positions in [0, L)
    x = frame_positions(p, L, g_far, g_near, wb)
    assert tuple(x.shape) == (H, n)
    assert torch.isfinite(x).all()
    assert bool((x >= g_far - tol).all()) and bool((x <= g_near + tol).all())

    min_gap = min(1.0, (g_near - g_far) / (n - 1)) - tol
    for h in range(H):
        order = torch.argsort(p[h])          # oldest (smallest p) first
        xs = x[h, order]
        d = xs[1:] - xs[:-1]
        assert bool((d >= -tol).all()), "older tokens must map to smaller-or-equal frame positions"
        assert bool((d >= min_gap).all()), (d.min().item(), min_gap)


# ---------------------------------------------------------------- 8. merge (v2: one round, chains followed)

def _filled_field(model, cfg, n_wells, seed):
    """SGFField with n_wells unmerged wells (G large, no merges yet)."""
    cache = SGFField(cfg, model, anchor_len=4, G=10**6, W=8, B=4, S=10**7, chunk=8, sink_ids=set())
    n_tok = 4 + n_wells + 8 + 3
    _run(cache, model, _ids(n_tok, cfg, seed=seed), [1] * n_tok)
    assert cache.n >= n_wells
    return cache


def _moments(cache, cl, n):
    M = cache.wm[cl][:, :n].double()
    return (M.sum(1), (M[:, :, None] * cache.wk[cl][:, :n].double()).sum(1),
            (M[:, :, None] * cache.wv[cl][:, :n].double()).sum(1), (M * cache.wp[cl][:, :n].double()).sum(1))


@pytest.mark.parametrize("frac,max_rounds", [(0.25, 1), (0.45, 1), (0.8, 6)])
def test_merge_conserves_mass_and_moments(tiny, frac, max_rounds):
    cfg, _, model = tiny
    cache = _filled_field(model, cfg, 60, seed=11)
    n = cache.n
    m = int(n * frac)
    for cl in (0, cfg.n_layers * cfg.n_loops - 1):
        before = _moments(cache, cl, n)
        r0 = cache.merge_rounds
        cache._merge_layer(cl, m)
        assert cache.merge_rounds - r0 <= max_rounds
        after = _moments(cache, cl, n - m)
        for b, a in zip(before, after):
            assert torch.allclose(a, b, rtol=1e-5, atol=1e-4)
        assert bool((cache.wm[cl][:, :n - m] >= 1.0 - 1e-6).all())
        assert torch.isfinite(cache.wk[cl][:, :n - m]).all()


def test_merge_exact_ties_terminate(tiny):
    cfg, _, model = tiny
    cache = _filled_field(model, cfg, 60, seed=12)
    n, cl = cache.n, 0
    for blk in (20, 40):                                     # three identical copies of wells 0..19
        cache.wk[cl][:, blk:blk + 20] = cache.wk[cl][:, :20]
        cache.wm[cl][:, blk:blk + 20] = cache.wm[cl][:, :20]
    before = _moments(cache, cl, n)
    cache._merge_layer(cl, 30)
    after = _moments(cache, cl, n - 30)
    for b, a in zip(before, after):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-4)


def test_sgf_merge_rounds_one_per_call(tiny):
    cfg, _, model = tiny
    cache = SGFField(cfg, model, anchor_len=4, G=32, W=8, B=8, S=64, chunk=8, sink_ids=set())
    calls = 0
    orig = cache._merge_layer

    def counted(cl, m):
        nonlocal calls
        calls += 1
        return orig(cl, m)
    cache._merge_layer = counted
    logits = _run(cache, model, _ids(400, cfg, seed=13), [8] * 50)
    assert torch.isfinite(logits).all()
    assert calls > 0 and cache.merge_rounds == calls


# ---------------------------------------------------------------- 9. orbital joint rehydration

def test_joint_rehydrate_matches_capture(tiny):
    from sgf import orbital
    cfg, _, model = tiny
    ids = _ids(700, cfg, seed=14)
    a, pre = 8, 16
    r1, r2, r3 = orbital.Record(100, 120, "a"), orbital.Record(120, 130, "b"), orbital.Record(300, 340, "c")
    kj, vj = orbital.rehydrate(model, ids, [r1, r2, r3], anchor_len=a, pre_tokens=pre, joint=True)
    ks, vs = orbital.rehydrate(model, ids, [r1, r2, r3], anchor_len=a, pre_tokens=pre, joint=False)
    assert kj[0].shape == ks[0].shape == (cfg.n_kv, 70, cfg.head_dim)
    # joint sequence = [anchor][84:130][284:340]; check every record against a Capture run of that sequence
    seq = torch.cat([ids[:a], ids[84:130], ids[284:340]])
    cap = orbital.Capture(cfg, model)
    model.forward(seq, cap)
    want = torch.cat([torch.arange(a + 16, a + 46), torch.arange(a + 46 + 16, a + 46 + 56)])
    for cl in (0, 3):
        assert torch.allclose(kj[cl], cap.k[cl][:, want], atol=1e-5)
        assert torch.allclose(vj[cl], cap.v[cl][:, want], atol=1e-5)
    # first record has the same context either way
    assert torch.allclose(kj[2][:, :20], ks[2][:, :20], atol=1e-5)
    # one record: joint == separate
    k1, _ = orbital.rehydrate(model, ids, [r3], anchor_len=a, pre_tokens=pre, joint=True)
    k2, _ = orbital.rehydrate(model, ids, [r3], anchor_len=a, pre_tokens=pre, joint=False)
    assert torch.allclose(k1[1], k2[1], atol=1e-6)
