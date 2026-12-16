"""Offline CPU fp32 comparisons to native Transformers and exact FullKV."""
import pytest
import torch

from sgf.caches import FullKV, SGFField
from sgf.hf_adapter import HFAdapter


@pytest.fixture(params=["Llama", "Qwen2"])
def model(request):
    hf = pytest.importorskip("transformers")
    config = getattr(hf, request.param + "Config")(
        vocab_size=113, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=128,
        rope_theta=500000.0, attention_dropout=0.0, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(73)
        network = getattr(hf, request.param + "ForCausalLM")(config).float().eval()
        # Random HF initialization normally zeros the Qwen2 projection biases.
        for layer in network.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                if proj.bias is not None:
                    torch.nn.init.normal_(proj.bias, std=0.1)
    return network


@torch.no_grad()
def test_no_eviction_matches_hf_and_fullkv(model):
    adapter = HFAdapter(model)
    cfg = adapter.cfg
    ids = torch.arange(37).reshape(1, -1)
    # Capture attention before the output projection, as well as end-to-end logits.
    traces = [[] for _ in model.model.layers]
    handles = [layer.self_attn.o_proj.register_forward_pre_hook(
        lambda mod, args, i=i: traces[i].append(args[0].clone()))
        for i, layer in enumerate(model.model.layers)]
    try:
        native = model(input_ids=ids, use_cache=False).logits[0]
        expected = [t.pop() for t in traces]
        full = FullKV(cfg, adapter, max_len=ids.numel())
        field = SGFField(cfg, adapter, anchor_len=3, W=48, B=8, G=8, S=128, R=0, chunk=11)
        results = []
        for cache in (full, field):
            actual = torch.cat([adapter.forward(chunk, cache, logits="all")
                                for chunk in ids.split([11, 11, 11, 3, 1], dim=1)])
            assert (actual - native).abs().max().item() < 1e-5
            for trace, target in zip(traces, expected):
                assert (torch.cat(trace, 1) - target).abs().max().item() < 1e-5
                trace.clear()
            results.append(actual)
        assert (results[0] - results[1]).abs().max().item() < 1e-5
        assert field.seen == full.len == ids.numel() and field.n == 0
    finally:
        for handle in handles:
            handle.remove()


def test_compression_and_input_guards(model):
    adapter = HFAdapter(model)
    field = SGFField(adapter.cfg, adapter, anchor_len=2, W=4, B=4, G=6, S=24, R=0, chunk=8)
    with pytest.raises(ValueError, match="one nonempty"):
        adapter.forward(torch.ones(2, 3, dtype=torch.long), field)
    for chunk in torch.arange(48).split(8):
        assert adapter.forward(chunk, field, logits="none") is None
    result = adapter.forward(torch.tensor([5]), field)
    assert result.shape == (1, adapter.cfg.vocab) and torch.isfinite(result).all()
    assert field.n == 6 and field.merge_rounds > 0 and field.seen == 49
    model.model.layers[0].self_attn.sliding_window = 8
    with pytest.raises(ValueError, match="full-context"):
        HFAdapter(model)
