"""CPU tests for FastNB (sgf/decode/engine.py) and the torch fallbacks in sgf/decode/kernels.py.

Run on the remote CPU box only (not on the Mac):  pytest tests/test_engine.py
Reference = NBModel.forward driving SGFDecode (frame_update="absorb"), exactly as in tests/test_decode.py.
The CUDA graph test is skipped without a GPU.
"""
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pytest
import torch
import torch.nn.functional as F

from sgf.nb_model import NBConfig, NBModel, rmsnorm
from sgf.caches import SGFField
from sgf.decode.state import SGFDecode
from sgf.decode.engine import FastNB
from sgf.decode import kernels

CAPTURE = (0, 1, 3)  # tiny config has cache layers 0..3


# ---------------------------------------------------------------- helpers

@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = NBConfig.tiny()
    sd = NBModel.random_state_dict(cfg, seed=0)
    model = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",))
    return cfg, model


def _ids(n, cfg, seed, vocab=None):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab or cfg.vocab, (n,), generator=g)


def _field(model, cfg, S, sink_ids=()):
    return SGFField(cfg, model, anchor_len=4, G=16, W=8, B=4, S=S, chunk=8, sink_ids=sink_ids,
                    frame_update="absorb")


@torch.no_grad()
def _prefill(field, model, ids, sizes):
    pos = 0
    for s in sizes:
        model.forward(ids[pos:pos + s], field, logits="all")
        pos += s
    assert pos == len(ids)


def _start(model, cfg, S, prompt_sizes, seed=3):
    """Prefilled SGFField (absorb mode) for the given prompt chunks."""
    field = _field(model, cfg, S)
    _prefill(field, model, _ids(sum(prompt_sizes), cfg, seed=seed), prompt_sizes)
    return field


@torch.no_grad()
def _nbmodel_with_residuals(model, ids, dec, capture):
    """NBModel.forward's loop, plus the residual stream after each cache layer in `capture` (logits for all rows)."""
    cfg = model.cfg
    dec.begin(ids)
    h = model.embed[ids].float()
    caps = {}
    for loop in range(cfg.n_loops):
        for i in range(cfg.n_layers):
            h = model._layer(i, loop, h, dec)
            cl = loop * cfg.n_layers + i
            if cl in capture:
                caps[cl] = h
        h = rmsnorm(h, model.norm[h.device], cfg.eps)
    dec.end()
    logits = F.linear(h.to(model.dtype), model.lm_head).float()
    return logits, [caps[c] for c in capture]


# ---------------------------------------------------------------- kernels (torch fallback)

def test_quant_roundtrip_within_half_a_step(tiny):
    cfg, model = tiny
    w = model.layers[0]["o"]  # [H, nh*d] = [64, 64]
    q, s = kernels.quant_i8(w, group=16)
    assert q.dtype == torch.int8 and s.shape == (w.shape[0], w.shape[1] // 16)
    err = (kernels.dequant_i8(q, s, dtype=torch.float32) - w).abs()
    step = s.repeat_interleave(16, dim=1)
    assert bool((err <= 0.5 * step + 1e-7).all())


def test_gemv_fallbacks_match_linear(tiny):
    torch.manual_seed(1)
    x = torch.randn(3, 64)
    w = torch.randn(40, 64) * 0.1
    assert torch.allclose(kernels.gemv_f16(x, w), F.linear(x, w), atol=1e-6)
    q, s = kernels.quant_i8(w, group=16)
    ref = F.linear(x, kernels.dequant_i8(q, s, dtype=torch.float32))
    assert torch.allclose(kernels.gemv_i8(x, q, s), ref, atol=1e-6)


# ---------------------------------------------------------------- FastNB fp16 == NBModel + SGFDecode

CASES = [("identity", 10 ** 6, [6, 6]), ("frame", 24, [8, 8, 8, 8])]


@pytest.mark.parametrize("mode,S,prompt", CASES)
@pytest.mark.parametrize("T", [1, 8])
def test_fp16_matches_nbmodel_sgfdecode_100_tokens(tiny, mode, S, prompt, T):
    cfg, model = tiny
    field = _start(model, cfg, S, prompt)
    if mode == "frame":
        assert field.seen > field.A + field.S, "prefill should already be in frame mode"
    ids = _ids(100, cfg, seed=21)
    sizes = [T] * (100 // T) + [1] * (100 % T)
    dec_ref = SGFDecode(copy.deepcopy(field), t_max=8)
    dec_cap = SGFDecode(copy.deepcopy(field), t_max=8)
    dec_fast = SGFDecode(copy.deepcopy(field), t_max=8)
    fast = FastNB(model, "fp16")
    pos = 0
    for s in sizes:
        chunk = ids[pos:pos + s]
        pos += s
        lr = model.forward(chunk, dec_ref, logits="all")
        lc, caps_ref = _nbmodel_with_residuals(model, chunk, dec_cap, CAPTURE)
        assert torch.allclose(lr, lc, atol=1e-5), "reference loop disagrees with NBModel.forward"
        lf, caps = fast.step(dec_fast, chunk, capture=CAPTURE)
        assert torch.isfinite(lf).all()
        diff = float((lr - lf).abs().max())
        assert diff < 1e-3, f"logits differ by {diff:.3e} after {pos} tokens"
        for cl, a, b in zip(CAPTURE, caps_ref, caps):
            assert torch.allclose(a, b, atol=1e-3), f"residual after cache layer {cl} differs at token {pos}"
    assert dec_ref.field.n > 0, "the run should have absorbed tokens into wells"
    assert dec_fast.stats() == dec_ref.stats()
    if mode == "frame":
        assert dec_fast.static_frame is True


def test_fp16_recalled_pool_frame_mode(tiny):
    cfg, model = tiny
    field = _start(model, cfg, 24, [10, 10])
    g = torch.Generator().manual_seed(5)
    ks = [torch.randn(cfg.n_kv, 6, cfg.head_dim, generator=g) * 0.5 for _ in range(cfg.n_cache_layers)]
    vs = [torch.randn(cfg.n_kv, 6, cfg.head_dim, generator=g) * 0.5 for _ in range(cfg.n_cache_layers)]
    field.set_recalled(ks, vs)
    dec_ref = SGFDecode(copy.deepcopy(field), t_max=8)
    dec_fast = SGFDecode(copy.deepcopy(field), t_max=8)
    fast = FastNB(model, "fp16")
    ids = _ids(60, cfg, seed=14)
    for t in range(60):
        lr = model.forward(ids[t:t + 1], dec_ref, logits="all")
        lf = fast.step(dec_fast, ids[t:t + 1])
        assert float((lr - lf).abs().max()) < 1e-3, f"token {t}"


# ---------------------------------------------------------------- device-buffer path == plain path

@pytest.mark.parametrize("mode,S,prompt", CASES)
@pytest.mark.parametrize("T", [1, 8])
def test_device_buffer_path_equals_plain_path(tiny, mode, S, prompt, T):
    cfg, model = tiny
    field = _start(model, cfg, S, prompt)
    dec_p = SGFDecode(copy.deepcopy(field), t_max=8)
    dec_d = SGFDecode(copy.deepcopy(field), t_max=8)
    fast = FastNB(model, "fp16")
    ids = _ids(100, cfg, seed=31)
    sizes = [T] * (100 // T) + [1] * (100 % T)
    pos, worst = 0, 0.0
    for s in sizes:
        chunk = ids[pos:pos + s]
        pos += s
        lp, cp = fast.step(dec_p, chunk, capture=CAPTURE, plain=True)
        ld, cd = fast.step(dec_d, chunk, capture=CAPTURE)
        worst = max(worst, float((lp - ld).abs().max()))
        for a, b in zip(cp, cd):
            assert torch.allclose(a, b, atol=1e-5)
    assert worst < 1e-5, f"device path differs from plain path by {worst:.3e}"


# ---------------------------------------------------------------- int8 weights

def test_int8_logits_close_to_fp16(tiny):
    cfg, model = tiny
    field = _start(model, cfg, 24, [8, 8, 8, 8])
    dec16 = SGFDecode(copy.deepcopy(field), t_max=8)
    dec8 = SGFDecode(copy.deepcopy(field), t_max=8)
    f16, f8 = FastNB(model, "fp16"), FastNB(model, "int8")
    ids = _ids(60, cfg, seed=41)
    worst, agree, rng = 0.0, 0, 0.0
    for t in range(60):
        l16 = f16.step(dec16, ids[t:t + 1])
        l8 = f8.step(dec8, ids[t:t + 1])
        assert torch.isfinite(l8).all()
        worst = max(worst, float((l16 - l8).abs().max()))
        rng = max(rng, float(l16.abs().max()))
        agree += int(l16.argmax() == l8.argmax())
    print(f"\nint8 vs fp16 (tiny random model, 60 tokens): max |dlogit| = {worst:.4e}, "
          f"max |logit| = {rng:.4e}, top-1 agreement = {agree / 60:.3f}")
    assert worst < 0.1 * rng, "int8 logits drifted too far from fp16"


# ---------------------------------------------------------------- CUDA graphs (GPU only)

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_equals_eager_on_gpu(tiny):
    cfg, model = tiny
    dev = torch.device("cuda:0")
    model_g = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg, seed=0), dtype=torch.float16,
                                      devices=("cuda:0",))
    field = SGFField(cfg, model_g, anchor_len=4, G=16, W=8, B=4, S=24, chunk=8, frame_update="absorb")
    model_g.forward(_ids(16, cfg, seed=3).to(dev), field, logits="all")
    dec_e = SGFDecode(copy.deepcopy(field), t_max=8)
    dec_g = SGFDecode(copy.deepcopy(field), t_max=8)
    fast = FastNB(model_g, "fp16")
    ids = _ids(40, cfg, seed=5)
    for t in range(40):
        le = fast.step(dec_e, ids[t:t + 1])
        lg = fast.step(dec_g, ids[t:t + 1], graph=True)
        assert float((le - lg).abs().max()) < 1e-2, f"token {t}"
