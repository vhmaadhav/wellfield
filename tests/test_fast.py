"""Regression checks for grouped attention, chunked inference and the optional CUDA path."""
import pytest
import torch
import torch.nn.functional as F

from sgf import cuda_ops
from sgf.caches import FullKV, SGFField, gqa_attn, inv_freq, rope
from sgf.nb_model import NBConfig, NBModel

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("t", [1, 7])
@pytest.mark.parametrize("kind", ["causal", "mass", "flat"])
def test_grouped_attention(t, kind):
    torch.manual_seed(123)
    q = torch.randn(12, t, 16)
    k, v = torch.randn(2, 2, 23, 16)
    mask = torch.rand(1, t, 23) > .2 if kind == "causal" else torch.randn(2, t, 23)
    ref = F.scaled_dot_product_attention(q, k.repeat_interleave(6, 0), v.repeat_interleave(6, 0),
                                         attn_mask=mask if kind == "causal" else mask.repeat_interleave(6, 0))
    if kind == "flat":
        mask = mask.repeat(1, 6, 1)
    torch.testing.assert_close(gqa_attn(q, k, v, mask), ref.transpose(0, 1).reshape(t, -1))


def test_packed_prefill():
    cfg = NBConfig.tiny()
    model = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg))
    ids = torch.arange(41)
    expected = model.forward(ids, FullKV(cfg, model, 41))
    model.pack_projections()
    cache = FullKV(cfg, model, 41)
    assert model.forward(ids[:37], cache, logits="none") is None
    torch.testing.assert_close(model.forward(ids[37:], cache), expected, atol=1e-4, rtol=0)


@gpu
def test_cuda_kernels():
    device = torch.device("cuda:0")
    assert cuda_ops.kernels(device)
    torch.manual_seed(7)
    k = torch.randn(8, 1479, 128, device=device)
    k[:, 700:800] = k[:, :100]
    mass = torch.randint(1, 200, (8, 1479), device=device).float()
    sq = k.square().sum(-1)
    cost = (sq[:, :, None] + sq[:, None, :] - 2 * (k @ k.transpose(1, 2))).clamp_min_(0)
    cost.mul_(mass[:, :, None] * mass[:, None] / (mass[:, :, None] + mass[:, None]))
    cost.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    values, indices = cuda_ops.ward_min(k, mass)
    expected, nn = cost.min(-1)
    torch.testing.assert_close(indices, nn)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    pos = torch.rand(8, 1479, device=device) * 4096
    out = cuda_ops.rotate(k.half(), pos, inv_freq(128, 1.2e8, device))
    torch.testing.assert_close(out, rope(k.half(), pos, 1.2e8), rtol=.001, atol=.0001)


@gpu
def test_cuda_field():
    cfg = NBConfig.tiny()
    cfg.head_dim = 32
    model = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg), dtype=torch.float16, devices=("cuda:0",))
    model.pack_projections()
    caches = [SGFField(cfg, model, anchor_len=4, G=32, W=8, B=8, S=128, R=16, chunk=16,
                       sink_ids={16, 17}, cuda_kernels=use) for use in (False, True)]
    for i in range(12):
        ids = torch.arange(16) + i * 16
        a, b = [model.forward(ids, c, logits="all") for c in caches]
        torch.testing.assert_close(a, b, atol=.015, rtol=.015)
    for c in caches:
        assert c.stats()["well_mass"].eq(192 - 4 - 8 - 2).all()


def test_compact_prompt():
    from sgf.orbital import Record, compact_prompt
    records = [Record(17, 22, ""), Record(3, 6, ""), Record(11, 14, ""), Record(9, 12, "")]
    ids = torch.arange(25)
    assert compact_prompt(ids, records, 5, 21).tolist() == [*range(6), *range(9, 14), *range(17, 25)]
    assert torch.equal(compact_prompt(ids, [], 12, 7), ids)


@gpu
def test_batched_merge_matches_portable():
    cfg = NBConfig.tiny()
    cfg.n_layers = 3
    model = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg), devices=("cuda:0",))
    torch.manual_seed(33)
    a, b = [SGFField(cfg, model, G=64) for _ in range(2)]
    a.n = b.n = 113
    for i in range(cfg.n_cache_layers):
        for left, right in zip((a.wk, a.wv, a.wp, a.wm), (b.wk, b.wv, b.wp, b.wm)):
            if left is a.wm:
                left[i].random_(1, 34)
            else:
                left[i].normal_()
            right[i].copy_(left[i])
        a._merge_layer(i, 49)
    assert b._merge_once(list(range(cfg.n_cache_layers)), 49)
    for i in range(cfg.n_cache_layers):
        for left, right in zip((a.wk, a.wv, a.wp, a.wm), (b.wk, b.wv, b.wp, b.wm)):
            torch.testing.assert_close(left[i][:, :64], right[i][:, :64])


def test_compact_context_clips_and_merges():
    from sgf.orbital import Record, compact_prompt
    ids = torch.arange(60)
    selected = [Record(1, 4, ""), Record(15, 20, ""), Record(22, 27, ""), Record(54, 59, "")]
    got = compact_prompt(ids, selected, 4, 57, context=3)
    assert got.tolist() == [*range(7), *range(12, 30), *range(51, 60)]
    with pytest.raises(ValueError):
        compact_prompt(ids, selected, 4, 57, context=-1)


@gpu
def test_document_qa(monkeypatch):
    from sgf import run_ruler
    from sgf.answer import DocumentQA

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "<u>" + messages[0]["content"] + "<a>"

        def __call__(self, text, **kwargs):
            return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i+1) for i in range(len(text))]}

        def get_vocab(self):
            return {}

        def decode(self, tokens, **kwargs):
            return str(tokens)

    cfg = NBConfig.tiny()
    model = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg), devices=("cuda:0",))
    monkeypatch.setattr(run_ruler, "load_tokenizer", lambda _: Tokenizer())
    monkeypatch.setattr(NBModel, "from_pretrained", lambda *args, **kwargs: model)
    qa = DocumentQA("tiny")
    doc = "Filler goes here. " * 20 + "Bluebird sings in May." + " More filler." * 100
    result = qa.ask(doc, "Bluebird?", max_new=2)
    assert result["orbital"]["selected"] > 0
    assert result["prefill_tokens"] < result["prompt_tokens"]
    assert result["decode_tokens"] == 2

    args = run_ruler.parse_args(["--model", "tiny", "--arm", "sgf_orb", "--recall-mass-cap", "4",
                                 "--compare-recall-cap", "--W", "64", "--G", "128", "--chunk", "128"])
    paired, _ = run_ruler.generate(model, qa.tokenizer, args, qa.devices, doc + "\nBluebird?", "", 2,
                                   qa.anchor, set(), qa.stops, body_end=len(doc))
    assert paired["orbital"]["selected"] > 0
    assert "uncapped_pred" in paired


def test_recall_mass_cap_only_applies_at_read():
    cfg = NBConfig.tiny()
    model = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg))
    field = SGFField(cfg, model, recall_mass_cap=4)
    field.n = 3
    mass = torch.tensor([1., 4., 1024.]).expand(cfg.n_kv, -1)
    for weights in field.wm:
        weights[:, :3] = mass
    rec = [torch.zeros(cfg.n_kv, 1, cfg.head_dim) for _ in field.wm]
    for recalled in (False, True, False):
        if recalled:
            field.set_recalled(rec, rec)
        else:
            field.clear_recalled()
        field.begin(torch.tensor([5]))
        bias = field._per_dev(torch.device("cpu"))["bias"][0]
        torch.testing.assert_close(bias, (mass.clamp_max(4) if recalled else mass).log())
        torch.testing.assert_close(field.wm[0][:, :3], mass)


@gpu
def test_fused_backbone_kernels():
    from sgf.nb_model import rmsnorm
    dev = torch.device("cuda:0")
    torch.manual_seed(9)
    for H in (64, 3072):
        h = torch.randn(7, H, dtype=torch.float32, device=dev)
        delta = torch.randn(7, H, dtype=torch.float16, device=dev)
        w = 1.0 + torch.randn(H, dtype=torch.float32, device=dev) * 0.1
        ref_x = rmsnorm(h, w, 1e-5).half()
        got_x = cuda_ops.rmsnorm_f16(h, w, 1e-5)
        torch.testing.assert_close(got_x, ref_x, atol=2e-3, rtol=2e-3)

        h2 = h.clone()
        ref_h = h + delta.float()
        ref_x2 = rmsnorm(ref_h, w, 1e-5).half()
        got_x2 = cuda_ops.add_rmsnorm_f16(h2, delta, w, 1e-5)
        torch.testing.assert_close(h2, ref_h, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(got_x2, ref_x2, atol=2e-3, rtol=2e-3)

        h3 = h.clone()
        ref_h3 = rmsnorm(h + delta.float(), w, 1e-5)
        cuda_ops.add_rmsnorm_f32_inplace(h3, delta, w, 1e-5)
        torch.testing.assert_close(h3, ref_h3, atol=1e-4, rtol=1e-4)

    gu = torch.randn(5, 256, dtype=torch.float16, device=dev)
    g, u = gu.chunk(2, dim=1)
    ref_m = (F.silu(g.float()) * u.float()).half()
    got_m = cuda_ops.silu_mul_packed(gu)
    torch.testing.assert_close(got_m, ref_m, atol=2e-3, rtol=2e-3)


@gpu
def test_sgf_decode_attn_and_graph_matches_portable():
    cfg = NBConfig.tiny()
    cfg.head_dim = 32
    sd = NBModel.random_state_dict(cfg, seed=21)
    m_ref = NBModel.from_state_dict(cfg, sd, dtype=torch.float16, devices=("cuda:0",))
    m_ref.pack_projections()
    m_ref.use_cuda_ops = False
    m_fast = NBModel.from_state_dict(cfg, sd, dtype=torch.float16, devices=("cuda:0",))
    m_fast.pack_projections()
    m_fast.use_cuda_ops = True

    c_ref = SGFField(cfg, m_ref, anchor_len=4, G=32, W=8, B=8, S=64, R=16, chunk=16,
                     sink_ids={16}, cuda_kernels=False, fast_kernels=False)
    c_fast = SGFField(cfg, m_fast, anchor_len=4, G=32, W=8, B=8, S=64, R=16, chunk=16,
                      sink_ids={16}, cuda_kernels=True, fast_kernels=True, merge_cuda=True)
    # Prefill past frame boundary (A+S=68) so wells + frame + bias are active
    ids = torch.arange(1, 101) % cfg.vocab
    for i in range(0, 96, 16):
        lg_r = m_ref.forward(ids[i:i + 16], c_ref, logits="last")
        lg_f = m_fast.forward(ids[i:i + 16], c_fast, logits="last")
        torch.testing.assert_close(lg_f, lg_r, atol=0.03, rtol=0.03)
    # Eager decode steps
    for t in range(96, 98):
        lg_r = m_ref.forward(ids[t:t + 1], c_ref, logits="last")
        lg_f = m_fast.forward(ids[t:t + 1], c_fast, logits="last")
        torch.testing.assert_close(lg_f, lg_r, atol=0.03, rtol=0.03)
    # Graphed decode steps vs eager portable
    dev = torch.device("cuda:0")
    assert c_fast.can_graph_decode(dev)
    c_fast.setup_graph_buffers(dev)
    g_tok = torch.tensor([int(ids[98])], dtype=torch.long, device=dev)
    c_fast.prepare_graph_step(dev)
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    graph = torch.cuda.CUDAGraph()
    c_fast._in_graph = True
    try:
        with torch.cuda.stream(s):
            with torch.cuda.graph(graph, stream=s):
                g_next = m_fast.forward_graphed_step(g_tok, c_fast)
    finally:
        c_fast._in_graph = False
    torch.cuda.current_stream(dev).wait_stream(s)
    for t in (98, 99):
        lg_r = m_ref.forward(ids[t:t + 1], c_ref, logits="last")
        g_tok.fill_(int(ids[t]))
        c_fast.prepare_graph_step(dev)
        graph.replay()
        c_fast.commit_graph_step(int(ids[t]))
        assert int(g_next.item()) == int(lg_r.argmax(-1).item())


@gpu
def test_ward_fp16_tc_accuracy():
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    k = torch.randn(8, 256, 128, device=dev)
    m = torch.randint(1, 30, (8, 256), device=dev).float()
    c32, nn32 = cuda_ops.ward_min(k, m, fp16_tc=False)
    c16, nn16 = cuda_ops.ward_min(k, m, fp16_tc=True)
    # Centered FP16 Tensor Core GEMM should agree on almost all nearest neighbors & costs
    agree = float((nn32 == nn16).float().mean().item())
    assert agree >= 0.98, f"ward_fp16 nn agreement too low: {agree}"
    torch.testing.assert_close(c16, c32, atol=0.5, rtol=0.01)


@gpu
def test_w4a16_and_w8a16_kernels():
    from sgf.quant import W4Linear, W8Linear
    dev = torch.device("cuda:0")
    torch.manual_seed(17)
    for rows, cols in ((256, 512), (128, 3072), (128, 6144)):
        w = torch.randn(rows, cols, dtype=torch.float16, device=dev) * 0.05
        x1 = torch.randn(1, cols, dtype=torch.float16, device=dev)
        x8 = torch.randn(8, cols, dtype=torch.float16, device=dev)
        scratch = torch.empty(rows * cols, dtype=torch.float16, device=dev)
        w4 = W4Linear.from_fp16(w)
        wd4 = w4.dequant_into(scratch).clone()
        y1_got = w4.forward(x1, scratch)
        y1_ref = F.linear(x1, wd4)
        torch.testing.assert_close(y1_got, y1_ref, atol=2e-2, rtol=2e-2)
        y8_got = w4.forward(x8, scratch)
        y8_ref = F.linear(x8, wd4)
        torch.testing.assert_close(y8_got, y8_ref, atol=2e-2, rtol=2e-2)
        if cols <= 4096:
            w8 = W8Linear.from_fp16(w)
            wd8 = w8.dequant_into(scratch).clone()
            torch.testing.assert_close(w8.forward(x1, scratch), F.linear(x1, wd8), atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(w8.forward(x8, scratch), F.linear(x8, wd8), atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_tp2_matches_single_gpu():
    from sgf.tp2 import NBModelTP2
    cfg = NBConfig(hidden=128, n_layers=2, n_loops=2, n_heads=8, n_kv=4, head_dim=32, inter=256, vocab=512,
                   eps=1e-5, theta=1e4, eos=1)
    sd = NBModel.random_state_dict(cfg, seed=77)
    m1 = NBModel.from_state_dict(cfg, sd, dtype=torch.float16, devices=("cuda:0",))
    m1.pack_projections()
    m2 = NBModelTP2.from_state_dict(cfg, sd, dtype=torch.float16, devices=("cuda:0", "cuda:1"))
    c1 = SGFField(cfg, m1, anchor_len=4, G=32, W=8, B=8, S=64, R=16, chunk=16, sink_ids=set())
    c2 = m2.make_sgf_cache(anchor_len=4, G=32, W=8, B=8, S=64, R=16, chunk=16, sink_ids=set())
    ids = torch.arange(1, 65) % cfg.vocab
    for i in range(0, 48, 16):
        lg1 = m1.forward(ids[i:i + 16], c1, logits="last")
        lg2 = m2.forward(ids[i:i + 16], c2, logits="last")
        torch.testing.assert_close(lg2, lg1, atol=0.05, rtol=0.05)
    for t in range(48, 52):
        lg1 = m1.forward(ids[t:t + 1], c1, logits="last")
        tok2 = m2.forward(ids[t:t + 1], c2, logits="argmax")
        assert tok2 == int(lg1.argmax(-1).item())


def test_well_mass_cap_and_recall_boost():
    cfg = NBConfig.tiny()
    model = NBModel.from_state_dict(cfg, NBModel.random_state_dict(cfg))
    field = SGFField(cfg, model, well_mass_cap=8, recall_mass_cap=2, recall_boost=1.5)
    field.n = 3
    mass = torch.tensor([1., 4., 1024.]).expand(cfg.n_kv, -1)
    for w in field.wm:
        w[:, :3] = mass
    field.begin(torch.tensor([5]))
    # Without recalled text, well_mass_cap=8 applies
    b0 = field._per_dev(torch.device("cpu"))["bias"][0]
    torch.testing.assert_close(b0, mass.clamp_max(8).log())
    # With recalled text, min(well_mass_cap=8, recall_mass_cap=2) = 2 applies
    rec = [torch.zeros(cfg.n_kv, 1, cfg.head_dim) for _ in field.wm]
    field.set_recalled(rec, rec)
    field.begin(torch.tensor([5]))
    b1 = field._per_dev(torch.device("cpu"))["bias"][0]
    torch.testing.assert_close(b1, mass.clamp_max(2).log())


def test_select_v2_coverage_multihop_neighbors_and_specificity():
    from sgf import orbital
    filler = [orbital.Record(i * 10, i * 10 + 10, f"The grass is green entry {i}.") for i in range(60)]
    # 1) Multi-query coverage (4 distinct rare keys)
    mq = list(filler)
    mq.extend([
        orbital.Record(600, 610, "Magic for alpha-fox is 1111."),
        orbital.Record(610, 620, "Magic for beta-wolf is 2222."),
        orbital.Record(620, 630, "Magic for gamma-bear is 3333."),
        orbital.Record(630, 640, "Magic for delta-hawk is 4444."),
    ])
    got = orbital.select_v2(mq, "What are the numbers for alpha-fox, beta-wolf, gamma-bear and delta-hawk?",
                            max_tokens=200, neighbors=0)
    txt = " ".join(r.text for r in got)
    for v in ("1111", "2222", "3333", "4444"):
        assert v in txt

    # 2) Multi-value (1 rare key, 4 needles)
    mv = list(filler)
    for idx, val in enumerate(("1001", "2002", "3003", "4004")):
        mv.append(orbital.Record(700 + idx * 10, 710 + idx * 10, f"Magic for emerald-owl is {val}."))
    got_mv = orbital.select_v2(mv, "What are all numbers for emerald-owl?", max_tokens=200, neighbors=0)
    txt_mv = " ".join(r.text for r in got_mv)
    for v in ("1001", "2002", "3003", "4004"):
        assert v in txt_mv

    # 3) Neighbor expansion captures pronoun-linked answer
    qa = list(filler)
    qa.append(orbital.Record(800, 815, "Shirley Temple portrayed Corliss Archer in Kiss and Tell."))
    qa.append(orbital.Record(815, 830, "She later served as Chief of Protocol."))
    got_qa = orbital.select_v2(qa, "What position was held by the woman who portrayed Corliss Archer?",
                               max_tokens=200, neighbors=1)
    assert "Chief of Protocol" in " ".join(r.text for r in got_qa)

    # 4) Specificity gate returns empty on corpus-wide aggregate query
    cwe = [orbital.Record(i * 5, i * 5 + 5, f"{i}. apple common list word") for i in range(50)]
    got_cwe = orbital.select_v2(cwe, "What are the 10 most common words in the above list?", max_tokens=200)
    assert got_cwe == []

    # 5) Verbatim deduplication prevents repeated boilerplate/paragraphs from filling the recall budget
    dup = list(filler)
    for rep in range(15):
        base = 2000 + rep * 40
        dup.append(orbital.Record(base, base + 20, "Normandy Normandy country located near the sea."))
        dup.append(orbital.Record(base + 20, base + 38, "Normandy is a historic region located in France."))
    got_dup = orbital.select_v2(dup, "In what country is Normandy located?", max_tokens=100, neighbors=0)
    assert "France" in " ".join(r.text for r in got_dup)
    assert len(got_dup) <= 3

    # 6) Multi-hop from film -> short heading -> +2 paragraph continuation
    mh = list(filler)
    mh.append(orbital.Record(3000, 3003, "Shirley Temple"))
    mh.append(orbital.Record(3003, 3035, "Shirley Temple Black was an American child actress and diplomat."))
    mh.append(orbital.Record(3035, 3060, "As an adult, she served as Chief of Protocol of the United States."))
    mh.append(orbital.Record(4000, 4025, "Kiss and Tell is a 1945 comedy film starring Shirley Temple as Corliss Archer."))
    got_mh = orbital.select_v2(mh, "What government position was held by the woman who portrayed Corliss Archer in Kiss and Tell?",
                               max_tokens=200, neighbors=1)
    assert "Chief of Protocol" in " ".join(r.text for r in got_mh)


def test_build_store_linear_matches_bisect():
    import bisect
    from sgf import orbital
    text = "First sentence here. Second sentence! Third one?\nFourth line here."
    offs = [(i, i + 1) for i in range(len(text))]
    got = orbital.build_store(text, offs, 0, len(text))
    starts = [o[0] for o in offs]
    ref = []
    for m in orbital._SENT.finditer(text, 0, len(text)):
        s, e = m.start(), m.end()
        frag = text[s:e].strip()
        if len(frag) < 8:
            continue
        ts = max(bisect.bisect_right(starts, s) - 1, 0)
        te = bisect.bisect_left(starts, e)
        if te > ts:
            ref.append(orbital.Record(ts, min(te, ts + 96), frag))
    assert got == ref


def test_sgf_anchor_larger_than_chunk():
    """SGFField with anchor_len > chunk (e.g. preserving 1-shot prefix) works cleanly across multi-chunk anchor fill."""
    cfg = NBConfig(hidden=64, n_layers=1, n_loops=2, n_heads=4, n_kv=2, head_dim=16, inter=128, vocab=128,
                   eps=1e-5, theta=1e4, eos=1)
    sd = NBModel.random_state_dict(cfg, seed=19)
    m = NBModel.from_state_dict(cfg, sd, dtype=torch.float32, devices=("cpu",))
    # While seen <= A + S and no absorb happens, SGFField must match FullKV even when A > chunk.
    c_sgf = SGFField(cfg, m, anchor_len=24, G=32, W=32, B=16, S=128, chunk=16, sink_ids=set(), R=16,
                     cuda_kernels=False)
    c_full = FullKV(cfg, m, max_len=128)
    ids = torch.arange(1, 57) % cfg.vocab
    for i in range(0, len(ids), 16):
        lg_s = m.forward(ids[i:i + 16], c_sgf, logits="last")
        lg_f = m.forward(ids[i:i + 16], c_full, logits="last")
        torch.testing.assert_close(lg_s, lg_f, atol=1e-5, rtol=1e-5)
    assert c_sgf.a == 24
    assert c_sgf.seen == 56


