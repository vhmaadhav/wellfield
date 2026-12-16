"""Use an existing eval-mode HF LlamaForCausalLM or Qwen2ForCausalLM in SGF.

    model = HFAdapter(hf_model.eval())
    cache = SGFField(model.cfg, model, W=512)
    next_logits = model.forward(input_ids, cache)

Single sequence, no padding, standard full-head RoPE. Reuses the original
modules without patching HF or keeping a second, growing HF cache. The caller
chooses a fresh cache per sequence and can use run_ruler.prefill for chunking.
"""
import math

import torch

from sgf.nb_model import NBConfig


class HFAdapter:
    """Map the HF pre-norm decoder and its GQA projections onto NBModel's cache API."""

    def __init__(self, model):
        if model.training:
            raise ValueError("call model.eval() for inference")
        c = model.config
        if c.model_type not in ("qwen2", "llama"):
            raise ValueError("expected a Qwen2 or Llama causal LM")
        rope = getattr(c, "rope_parameters", None) or getattr(c, "rope_scaling", None) or {}
        if (rope.get("rope_type", rope.get("type", "default")) != "default"
                or rope.get("partial_rotary_factor", getattr(c, "partial_rotary_factor", 1)) != 1):
            raise ValueError("only unscaled, full-head RoPE is supported")
        theta = rope.get("rope_theta", getattr(c, "rope_theta", 10000.0))
        dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        if dim % 2 or c.num_attention_heads % c.num_key_value_heads:
            raise ValueError("GQA requires even head dimensions and integral query groups")
        eos = c.eos_token_id
        self.cfg = NBConfig(hidden=c.hidden_size, n_layers=c.num_hidden_layers, n_loops=1,
                            n_heads=c.num_attention_heads, n_kv=c.num_key_value_heads,
                            head_dim=dim, inter=c.intermediate_size, vocab=c.vocab_size,
                            eps=c.rms_norm_eps, theta=float(theta),
                            eos=eos[0] if isinstance(eos, list) else eos)
        self.model = model
        self.dtype = model.model.embed_tokens.weight.dtype
        self.devices = list(dict.fromkeys(self.layer_device(i) for i in range(self.cfg.n_layers)))
        for layer in model.model.layers:
            attn = layer.self_attn
            if (getattr(attn, "sliding_window", None) or hasattr(attn, "q_norm")
                    or hasattr(attn, "k_norm") or not math.isclose(attn.scaling, dim ** -0.5)):
                raise ValueError("expected standard full-context scaled dot-product attention")
            if attn.q_proj.weight.dtype != self.dtype:
                raise ValueError("mixed projection dtypes are unsupported")

    def layer_device(self, cl):
        return self.model.model.layers[cl].self_attn.q_proj.weight.device

    def _attention(self, cl, attn, x, cache):
        # Preserve Qwen2 projection biases. SGF owns both rotary transforms and causality.
        t, d = x.size(1), self.cfg.head_dim
        q = attn.q_proj(x).reshape(t, self.cfg.n_heads, d)
        k = attn.k_proj(x).reshape(t, self.cfg.n_kv, d)
        v = attn.v_proj(x).reshape(t, self.cfg.n_kv, d)
        return attn.o_proj(cache.attend(cl, q, k, v).unsqueeze(0))

    @torch.no_grad()
    def forward(self, ids, cache, logits="last"):
        if ids.ndim not in (1, 2) or (ids.ndim == 2 and ids.size(0) != 1) or not ids.numel():
            raise ValueError("expected one nonempty unpadded sequence")
        if logits not in ("none", "last", "all"):
            raise ValueError("expected logits='none', 'last' or 'all'")
        decoder = self.model.model
        cache.begin(ids.reshape(-1))
        h = decoder.embed_tokens(ids.reshape(1, -1).to(decoder.embed_tokens.weight.device))
        for cl, layer in enumerate(decoder.layers):
            h = h.to(self.layer_device(cl))
            h = h + self._attention(cl, layer.self_attn, layer.input_layernorm(h), cache)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        cache.end()
        if logits == "none":
            return None
        h = decoder.norm(h.to(decoder.norm.weight.device))
        if logits == "last":
            h = h[:, -1:]
        return self.model.lm_head(h.to(self.model.lm_head.weight.device))[0].float()
