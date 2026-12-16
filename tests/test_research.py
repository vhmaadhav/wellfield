"""Unit tests for research baselines (rag arm, LongBench metrics) and principled SGF aggregation fixes."""
from __future__ import annotations

import math
import torch

from sgf import longbench, run_ruler
from sgf.caches import SGFField
from sgf.nb_model import NBConfig, NBModel


def _tiny():
    cfg = NBConfig(hidden=64, n_layers=1, n_loops=2, n_heads=4, n_kv=2, head_dim=16, inter=128, vocab=128,
                   eps=1e-5, theta=1e4, eos=1)
    sd = NBModel.random_state_dict(cfg, seed=101)
    m = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",))
    return cfg, m


def test_centered_bias_is_scale_invariant():
    cfg, m = _tiny()
    c = SGFField(cfg, m, anchor_len=4, G=16, W=8, B=4, S=64, chunk=8, sink_ids=set(),
                 cuda_kernels=False, bias_mode="centered")
    c.n = 4
    base_m = torch.tensor([[1.0, 4.0, 10.0, 25.0], [2.0, 2.0, 8.0, 20.0]])
    for cl in range(cfg.n_cache_layers):
        c.wm[cl][:, :4] = base_m
    b1 = c._compute_well_bias(list(range(cfg.n_cache_layers)))
    # Scaling all well masses by 1000x (e.g., 4K -> 4M tokens) must yield identical centered biases!
    for cl in range(cfg.n_cache_layers):
        c.wm[cl][:, :4] = base_m * 1000.0
    b2 = c._compute_well_bias(list(range(cfg.n_cache_layers)))
    torch.testing.assert_close(b1, b2, atol=1e-5, rtol=1e-5)
    # Pairwise well differences must equal exact log(m_i / m_j)
    diff = b1[0, 0, 3] - b1[0, 0, 0]
    assert abs(float(diff) - math.log(25.0)) < 1e-5


def test_sublinear_bias_bounded():
    cfg, m = _tiny()
    c = SGFField(cfg, m, anchor_len=4, G=16, W=8, B=4, S=64, chunk=8, sink_ids=set(),
                 cuda_kernels=False, bias_mode="sublinear")
    c.n = 3
    for cl in range(cfg.n_cache_layers):
        c.wm[cl][:, :3] = torch.tensor([[1.0, 30.0, 10000.0]] * cfg.n_kv)
    b = c._compute_well_bias([0])[0, 0]
    assert abs(float(b[0]) - 0.0) < 1e-6
    assert float(b[0]) < float(b[1]) < float(b[2]) < 2.5


def test_coherence_discounts_blurry_garbage_wells():
    cfg, m = _tiny()
    c = SGFField(cfg, m, anchor_len=4, G=16, W=8, B=4, S=64, chunk=8, sink_ids=set(),
                 cuda_kernels=False, coherence_alpha=2.0)
    c.n = 2
    # Well 0: pure repeated vector (||mu||^2 == wsq == 16.0 -> disp = 0 -> coherence = 1.0)
    # Well 1: garbage dump of opposite vectors (mu = 0, wsq = 16.0 -> disp = 1 -> coherence ~ 0)
    for cl in range(cfg.n_cache_layers):
        c.wm[cl][:, :2] = 30.0
        c.wk[cl][:, 0, :] = 1.0
        c.wsq[cl][:, 0] = float(cfg.head_dim)
        c.wk[cl][:, 1, :] = 0.0
        c.wsq[cl][:, 1] = float(cfg.head_dim)
    b = c._compute_well_bias([0])[0, 0]
    assert abs(float(b[0]) - math.log(30.0)) < 1e-4
    assert float(b[1]) < 0.05  # garbage dump loses its fake log(30) mass boost!


def test_coherence_and_freq_merge_end_to_end():
    cfg, m = _tiny()
    c = SGFField(cfg, m, anchor_len=4, G=8, W=8, B=4, S=64, chunk=8, sink_ids=set(),
                 cuda_kernels=False, bias_mode="centered", coherence_alpha=1.0, freq_merge_power=1.5)
    ids = torch.arange(1, 65) % cfg.vocab
    for i in range(0, len(ids), 8):
        lg = m.forward(ids[i:i + 8], c, logits="last")
        assert torch.isfinite(lg).all()
    assert c.n == 8
    # Exact Cauchy-Schwarz invariant: wsq >= ||wk||^2 for every surviving well
    for cl in range(cfg.n_cache_layers):
        mu_sq = c.wk[cl][:, :c.n].square().sum(-1)
        assert bool((c.wsq[cl][:, :c.n] + 1e-4 >= mu_sq).all())


def test_rag_arm_and_longbench_metrics():
    args = run_ruler.parse_args(["--model", "/tmp/m", "--arm", "rag", "--recall-v2", "--R", "512"])
    assert args.arm == "rag"
    lb_args = longbench.parse_args(["--model", "/tmp/m", "--arm", "sgf_orb", "--bias-mode", "centered",
                                    "--coherence-alpha", "1.5", "--freq-merge-power", "1.5"])
    assert lb_args.bias_mode == "centered"
    assert lb_args.coherence_alpha == 1.5
    assert lb_args.freq_merge_power == 1.5

    # Official LongBench count_score
    assert longbench.count_score("The final answer is: 14", "14") == 100.0
    assert longbench.count_score("Maybe 12 or 14", "14") == 50.0
    assert longbench.count_score("No numbers here", "14") == 0.0

    # Official LongBench rouge_l_f1
    assert longbench.rouge_l_f1("the cat sat on the mat", "the cat sat on the mat") == 100.0
    assert 0.0 < longbench.rouge_l_f1("the cat sat", "the cat sat on the mat") < 100.0
    assert longbench.rouge_l_f1("alpha beta", "gamma delta") == 0.0


def test_recall_sublinear_bias_mode():
    cfg, m = _tiny()
    c = SGFField(cfg, m, anchor_len=4, G=8, W=4, B=4, S=32, chunk=4,
                 cuda_kernels=False, bias_mode="recall_sublinear")
    c.n = 2
    c.wm[0][0, :2] = torch.tensor([1.0, 100.0])
    # Without recalled tokens (r == 0): exact log(m) preserved for aggregation
    b_no_rec = c._compute_well_bias([0])[0, 0]
    assert torch.allclose(b_no_rec, torch.tensor([0.0, math.log(100.0)]), atol=1e-5)
    # With recalled tokens (r > 0): parameter-free log(1 + log(m)) activates
    c.r = 4
    b_with_rec = c._compute_well_bias([0])[0, 0]
    assert torch.allclose(b_with_rec, torch.tensor([0.0, math.log1p(math.log(100.0))]), atol=1e-5)
    # CLI parsers accept recall_sublinear
    assert run_ruler.parse_args(["--model", "/tmp/m", "--arm", "sgf_orb", "--bias-mode", "recall_sublinear"]).bias_mode == "recall_sublinear"
    assert longbench.parse_args(["--model", "/tmp/m", "--arm", "sgf_orb", "--bias-mode", "recall_sublinear"]).bias_mode == "recall_sublinear"


def test_rehydrate_returns_none_when_all_records_inside_anchor():
    from sgf import orbital
    cfg, m = _tiny()
    ids = torch.arange(32, dtype=torch.long)
    rec = orbital.Record(tok_start=2, tok_end=8, text="abc")
    ks, vs = orbital.rehydrate(m, ids, [rec], anchor_len=16, pre_tokens=4, joint=True)
    assert ks is None and vs is None


def test_merge_metric_cli_forwarding():
    from sgf import serve
    cfg, m = _tiny()
    rr_default = run_ruler.parse_args(["--model", "/tmp/m", "--arm", "sgf"])
    assert rr_default.merge_metric == "ward"
    rr_ci = run_ruler.parse_args(["--model", "/tmp/m", "--arm", "sgf", "--merge-metric", "cosine_inv",
                                  "--no-cuda-kernels"])
    assert rr_ci.merge_metric == "cosine_inv"
    cache = run_ruler.make_cache("sgf", cfg, m, rr_ci, 64, 8, 4, set())
    assert cache.merge_metric == "cosine_inv"
    lb_ci = longbench.parse_args(["--model", "/tmp/m", "--arm", "sgf", "--merge-metric", "cosine_inv"])
    assert lb_ci.merge_metric == "cosine_inv"
    srv_ci = serve.parse_args(["--model", "/tmp/m", "--merge-metric", "cosine_inv", "--well-mass-cap", "4"])
    assert srv_ci.merge_metric == "cosine_inv"
    assert srv_ci.well_mass_cap == 4.0
