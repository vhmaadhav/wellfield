"""CPU unit tests for FP8 E4M3 quantization, NBModel(quant='fp8'), and FastNB(quant='fp8')."""
import copy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pytest
import torch
import torch.nn.functional as F

from sgf.caches import SGFField
from sgf.decode import kernels
from sgf.decode.engine import FastNB
from sgf.decode.state import SGFDecode
from sgf.nb_model import NBConfig, NBModel


@pytest.fixture(scope="module")
def tiny_sd():
    torch.manual_seed(0)
    cfg = NBConfig.tiny()
    sd = NBModel.random_state_dict(cfg, seed=0)
    return cfg, sd


def test_quant_fp8_roundtrip_shapes_and_accuracy(tiny_sd):
    _, sd = tiny_sd
    w = sd["model.layers.0.self_attn.o_proj.weight"]
    for grp in (None, 16):
        q, s = kernels.quant_fp8(w, group=grp)
        assert q.dtype == torch.float8_e4m3fn
        assert s.dtype == torch.float32
        assert q.shape == w.shape
        expected_ng = 1 if grp is None else w.shape[1] // grp
        assert s.shape == (w.shape[0], expected_ng)
        rec = kernels.dequant_fp8(q, s, dtype=torch.float32)
        rel_err = (rec - w).abs().max() / w.abs().max()
        assert float(rel_err) < 0.08


def test_linear_fp8_fallback_matches_dequant(tiny_sd):
    torch.manual_seed(2)
    x = torch.randn(19, 64)
    w = torch.randn(40, 64) * 0.1
    q, s = kernels.quant_fp8(w)
    ref = F.linear(x, kernels.dequant_fp8(q, s, dtype=torch.float32))
    got = kernels.linear_fp8(x, q, s)
    assert torch.allclose(got, ref, atol=1e-5)


def test_nbmodel_fp8_close_to_fp32(tiny_sd):
    cfg, sd = tiny_sd
    m32 = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",), quant="fp16")
    mfp8 = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",), quant="fp8")
    ids = torch.tensor([1, 5, 9, 13, 21, 33, 45, 55], dtype=torch.long)
    f32 = SGFField(cfg, m32, anchor_len=4, G=16, W=8, B=4, S=64, chunk=8, frame_update="absorb")
    ffp8 = SGFField(cfg, mfp8, anchor_len=4, G=16, W=8, B=4, S=64, chunk=8, frame_update="absorb")
    l32 = m32.forward(ids, f32, logits="last")
    lfp8 = mfp8.forward(ids, ffp8, logits="last")
    assert torch.isfinite(lfp8).all()
    assert int(l32.argmax()) == int(lfp8.argmax())
    assert float((l32 - lfp8).abs().max()) < 0.5


def test_fastnb_fp8_prefill_and_decode_match_nbmodel(tiny_sd):
    cfg, sd = tiny_sd
    mfp8 = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",), quant="fp8")
    fast = FastNB(copy.deepcopy(mfp8), quant="fp8", t_max=4, free_source=True)
    prompt = torch.tensor([3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47], dtype=torch.long)

    f_ref = SGFField(cfg, mfp8, anchor_len=4, G=16, W=8, B=4, S=24, chunk=6, frame_update="absorb")
    f_fast = SGFField(cfg, fast, anchor_len=4, G=16, W=8, B=4, S=24, chunk=6, frame_update="absorb")

    lg_ref = mfp8.forward(prompt[:6], f_ref, logits="last")
    lg_ref = mfp8.forward(prompt[6:], f_ref, logits="last")
    lg_fast = fast.forward(prompt[:6], f_fast, logits="last")
    lg_fast = fast.forward(prompt[6:], f_fast, logits="last")
    assert torch.allclose(lg_ref, lg_fast, atol=1e-4)

    dec_ref = SGFDecode(f_ref, t_max=4)
    dec_fast = SGFDecode(f_fast, t_max=4)
    tok = int(lg_ref.argmax())
    for _ in range(16):
        r = mfp8.forward(torch.tensor([tok], dtype=torch.long), dec_ref, logits="last")
        g = fast.step(dec_fast, [tok], graph=False)
        assert torch.allclose(r, g, atol=1e-4)
        tok = int(r.argmax())
