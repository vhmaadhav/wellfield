"""CPU tests for the DFlash2 drafter (sgf/decode/dflash.py) and the speculative loop (sgf/decode/spec.py).

Run on the remote CPU box only (not on the Mac):  pytest tests/test_dflash.py
The z-lab reference test needs tests/_ref/zlab_dflash_model.py (a test-only copy of dflash/model.py, MIT) and
transformers; it is skipped when either is missing.
"""
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pytest
import torch
import torch.nn.functional as F

from sgf.nb_model import NBConfig, NBModel
from sgf.caches import FullKV, SGFField
from sgf.decode.state import SGFDecode
from sgf.decode.dflash import DFlash2Config, DFlash2Draft, DraftOut, _grouped_conv
from sgf.decode.spec import greedy_generate, spec_generate

TCFG = NBConfig.tiny()                      # hidden 64, 2 layers x 2 loops = 4 cache layers, vocab 512
TARGET_IDS = (1, 2, 3)                      # cache layers the drafter reads (of 0..3)
DCFG = DFlash2Config(hidden=TCFG.hidden, n_layers=2, n_heads=TCFG.n_heads, n_kv=TCFG.n_kv,
                     head_dim=TCFG.head_dim, inter=128, vocab=TCFG.vocab, eps=TCFG.eps, theta=TCFG.theta,
                     block=8, mask_id=7, conv_k=2, conv_group=16, sel_rank=8, sel_top_k=4,
                     target_layer_ids=TARGET_IDS)
N_NEW = 60


@pytest.fixture(scope="module")
def target():
    return NBModel.from_state_dict(TCFG, NBModel.random_state_dict(TCFG, seed=0), dtype=torch.float32,
                                   devices=("cpu",))


def _drafter(seed=1):
    return DFlash2Draft.from_state_dict(DCFG, DFlash2Draft.random_state_dict(DCFG, seed=seed), torch.float32, "cpu")


def _prompt(n=12, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, TCFG.vocab, (n,), generator=g)


# conv --------------------------------------------------------------------------------------------------------------

def test_grouped_conv_matches_definition():
    g_ = torch.Generator().manual_seed(0)
    T, H, g, K = 5, 32, 8, 2
    G = H // g
    x = torch.randn(T, H, generator=g_)
    base = torch.randn(K, H, generator=g_)
    dyn = torch.randn(T, K, G, generator=g_)
    want = torch.zeros(T, H)
    for t in range(T):
        for o in range(K):
            if t - o >= 0:
                for h in range(H):
                    want[t, h] += (base[o, h] + dyn[t, o, h // g]) * x[t - o, h]
    assert torch.allclose(_grouped_conv(x, dyn, base, g), want, atol=1e-6)


# z-lab reference -----------------------------------------------------------------------------------------------------

def _zlab_module():
    path = REPO_ROOT / "tests" / "_ref" / "zlab_dflash_model.py"
    if not path.exists():
        pytest.skip("z-lab reference copy not present (tests/_ref/zlab_dflash_model.py)")
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("zlab_dflash_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_drafter_matches_zlab_reference():
    mod = _zlab_module()
    from transformers import Qwen3Config
    rc = Qwen3Config(
        vocab_size=DCFG.vocab, hidden_size=DCFG.hidden, intermediate_size=DCFG.inter,
        num_hidden_layers=DCFG.n_layers, num_attention_heads=DCFG.n_heads, num_key_value_heads=DCFG.n_kv,
        head_dim=DCFG.head_dim, rms_norm_eps=DCFG.eps, attention_bias=False, attention_dropout=0.0,
        rope_parameters={"rope_type": "default", "rope_theta": DCFG.theta}, layer_types=["full_attention"] * DCFG.n_layers,
        sliding_window=None, max_position_embeddings=4096, block_size=DCFG.block,
        num_target_layers=TCFG.n_cache_layers,
        dflash_config={"attention_mode": "gqa", "conv_group_size": DCFG.conv_group,
                       "conv_kernel_size": DCFG.conv_k, "mask_token_id": DCFG.mask_id,
                       "selector_rank": DCFG.sel_rank, "selector_top_k": DCFG.sel_top_k,
                       "target_layer_ids": list(TARGET_IDS)})
    ref = mod.DFlash2DraftModel(rc).eval()
    sd = DFlash2Draft.random_state_dict(DCFG, seed=1)
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    assert not unexpected and not [k for k in missing if "rotary" not in k], (missing, unexpected)

    g = torch.Generator().manual_seed(5)
    P, H, anchor = 10, DCFG.hidden, 17
    feats = torch.randn(P, DCFG.n_feats, generator=g)
    emb = torch.randn(DCFG.vocab, H, generator=g) * 0.5
    lm = torch.randn(DCFG.vocab, H, generator=g) * 0.2

    ours = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    ours.append_ctx(feats, torch.arange(P))
    out = ours.draft(anchor, P, emb, lm)

    with torch.no_grad():
        ids = torch.tensor([anchor] + [DCFG.mask_id] * (DCFG.block - 1))
        noise = F.embedding(ids, emb)[None]
        hid = ref(position_ids=torch.arange(P + DCFG.block)[None], noise_embedding=noise,
                  target_hidden=feats[None])[:, 1:]
        toks, cand, _ = ref.propose(hid, torch.tensor([anchor]), lambda h: F.linear(h, lm), 0.0)

    assert torch.allclose(out.hidden, hid[0], atol=1e-5), (out.hidden - hid[0]).abs().max()
    assert out.tokens == toks[0].tolist()
    assert torch.equal(torch.sort(out.candidates, -1).values, torch.sort(cand[0], -1).values)


def test_ctx_appends_are_incremental_and_windowed():
    sd = DFlash2Draft.random_state_dict(DCFG, seed=1)
    g = torch.Generator().manual_seed(7)
    P, H = 12, DCFG.hidden
    feats = torch.randn(P, DCFG.n_feats, generator=g)
    emb = torch.randn(DCFG.vocab, H, generator=g) * 0.5
    lm = torch.randn(DCFG.vocab, H, generator=g) * 0.2
    one = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    one.append_ctx(feats, torch.arange(P))
    two = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    two.append_ctx(feats[:5], torch.arange(5))
    two.append_ctx(feats[5:], torch.arange(5, P))
    a, b = one.draft(9, P, emb, lm), two.draft(9, P, emb, lm)
    assert a.tokens == b.tokens and torch.allclose(a.hidden, b.hidden, atol=1e-6)

    win = DFlash2Draft.from_state_dict(DCFG, sd, torch.float32, "cpu")
    win.append_ctx(feats[:8], torch.arange(8), ctx_window=4)
    win.append_ctx(feats[8:], torch.arange(8, P), ctx_window=4)
    assert win.n == 4 and win.seen == P
    assert win.draft(9, P, emb, lm).tokens is not None
    with pytest.raises(AssertionError):
        win.draft(9, P - 1, emb, lm)  # start must match the committed count


# lossless speculative decoding ---------------------------------------------------------------------------------------

class _Oracle:
    """Drafter stand-in proposing the true greedy continuation. corrupt=True makes draft index 2 wrong every 3rd step,
    which gives partial acceptance (acc = 2) and rollback. Context bookkeeping goes to the real drafter."""

    def __init__(self, real, truth, P, corrupt):
        self.real, self.truth, self.P, self.corrupt = real, truth, P, corrupt
        self.dev = real.dev
        self.calls = 0

    def append_ctx(self, *a, **k):
        self.real.append_ctx(*a, **k)

    def draft(self, anchor, start, emb, lm):
        j = start - self.P
        d = (list(self.truth[j + 1:j + 8]) + [0] * 7)[:7]  # may be out of step when absorb schedules differ
        if self.corrupt and self.calls % 3 == 2:
            d[2] = (d[2] + 1) % TCFG.vocab
        self.calls += 1
        return DraftOut(d, None, None, None)


def _make_cache(kind, model):
    if kind == "fullkv":
        return FullKV(TCFG, model, 256)
    # SGF decode state, no absorb inside the run (W large): the absorb cadence differs between token-by-token and
    # verify-step commits, so the lossless check is only meaningful before the first absorb.
    field = SGFField(TCFG, model, anchor_len=0, G=16, W=128, B=8, S=512, chunk=8, sink_ids=(),
                     frame_update="absorb")
    return SGFDecode(field, t_max=8)


@pytest.mark.parametrize("kind", ["fullkv", "sgf"])
@pytest.mark.parametrize("mode", ["random", "perfect", "corrupt"])
def test_spec_is_lossless(target, kind, mode):
    prompt = _prompt()
    truth = greedy_generate(target, _make_cache(kind, target), prompt, N_NEW + 8)
    drafter = _drafter()
    if mode != "random":
        drafter = _Oracle(drafter, truth, len(prompt), corrupt=(mode == "corrupt"))
    out, st = spec_generate(target, _make_cache(kind, target), drafter, prompt, N_NEW, capture_ids=TARGET_IDS)
    assert out == truth[:N_NEW]
    assert len(out) == N_NEW
    # stats are consistent: generated = prefill token + tokens produced per verify step
    assert st["prefill_tokens"] + sum(st["produced"]) == len(out)
    assert st["steps"] == len(st["produced"]) == len(st["accepted"])
    assert st["mean_accept_len"] == pytest.approx(sum(st["produced"]) / st["steps"])
    if mode == "perfect":
        # every verify step accepts all 7 drafts and emits 8 tokens, except the last one which is cut at max_new
        assert st["accepted"] == [7] * st["steps"]
        assert st["produced"][:-1] == [8] * (st["steps"] - 1)
    if mode == "corrupt":
        assert 2 in st["accepted"]


def _absorb_cache(model):
    """Small fifo (W=8, B=4): absorb runs at commit whenever f - W >= B, so a 80-token run absorbs many times."""
    field = SGFField(TCFG, model, anchor_len=0, G=16, W=8, B=4, S=512, chunk=8, sink_ids=(),
                     frame_update="absorb")
    return SGFDecode(field, t_max=8)


class _SpyDecode(SGFDecode):
    """Counts absorbs and checks that every rollback happens with no absorb since the last end()."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_abs, self._abs_at_end, self.n_rollbacks = 0, 0, 0

    def _absorb(self):
        self.n_abs += 1
        super()._absorb()

    def end(self):
        self._abs_at_end = self.n_abs
        super().end()

    def rollback(self, n):
        assert self.n_abs == self._abs_at_end, "rollback would cross an absorb"
        self.n_rollbacks += int(n > 0)
        super().rollback(n)


def _spy_cache(model):
    field = SGFField(TCFG, model, anchor_len=0, G=16, W=8, B=4, S=512, chunk=8, sink_ids=(),
                     frame_update="absorb")
    return _SpyDecode(field, t_max=8)


@pytest.mark.parametrize("mode", ["random", "perfect", "corrupt"])
def test_spec_lossless_with_absorbs(target, mode):
    """Exact reference: greedy committing at the same token counts as the spec run (stats commit_points)."""
    prompt, N = _prompt(), 80
    if mode == "random":
        out, st = spec_generate(target, _absorb_cache(target), _drafter(), prompt, N, capture_ids=TARGET_IDS)
    else:
        # the oracle proposes the greedy continuation of a first run's schedule; acceptance is partial where the
        # schedules diverge, which still exercises accept, reject and rollback
        _, st1 = spec_generate(target, _absorb_cache(target), _drafter(), prompt, N, capture_ids=TARGET_IDS)
        truth = greedy_generate(target, _absorb_cache(target), prompt, N + 8, commit_points=st1["commit_points"])
        oracle = _Oracle(_drafter(), truth, len(prompt), corrupt=(mode == "corrupt"))
        out, st = spec_generate(target, _absorb_cache(target), oracle, prompt, N, capture_ids=TARGET_IDS)
        assert sum(st["accepted"]) > 0
    want = greedy_generate(target, _absorb_cache(target), prompt, N, commit_points=st["commit_points"])
    assert out == want
    assert len(out) == N and st["absorbs"] >= 5
    assert st["commit_points"] == sorted(set(st["commit_points"]))


def test_rollback_never_crosses_an_absorb(target):
    prompt, N = _prompt(seed=8), 80
    cache = _spy_cache(target)
    out, st = spec_generate(target, cache, _drafter(seed=2), prompt, N, capture_ids=TARGET_IDS)
    want = greedy_generate(target, _absorb_cache(target), prompt, N, commit_points=st["commit_points"])
    assert out == want
    assert cache.n_abs >= 5 and cache.n_rollbacks > 0
    assert st["absorbs"] == cache.n_abs


def test_stop_token_truncates_like_greedy(target):
    prompt = _prompt(seed=4)
    truth = greedy_generate(target, FullKV(TCFG, target, 256), prompt, N_NEW)
    stop = (truth[10],)
    want = greedy_generate(target, FullKV(TCFG, target, 256), prompt, N_NEW, stop_ids=stop)
    got, _ = spec_generate(target, FullKV(TCFG, target, 256), _drafter(), prompt, N_NEW, stop_ids=stop,
                           capture_ids=TARGET_IDS)
    assert got == want and got[-1] == truth[10] and len(got) <= 11
