"""SmolVLM decoder-layer residual semantics (CPU, no real attention)."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from nanovllm_omni.models.smolvlm.smolvlm import SmolLM2DecoderLayer


class _DummyAttention(nn.Module):
    def __init__(self, num_heads, head_dim, scale, num_kv_heads) -> None:
        super().__init__()

    def forward(self, q, k, v):
        return q


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=16,
        rms_norm_eps=1e-5,
        head_dim=4,
        rope_theta=10000.0,
        rope_scaling=None,
        intermediate_size=16,
    )


def test_first_layer_matches_post_norm_reference() -> None:
    torch.manual_seed(0)
    config = _config()
    layer = SmolLM2DecoderLayer(config, attention_cls=_DummyAttention)
    # This layer is built without loading a checkpoint, so its custom
    # parallel linears keep their empty init. Fill every parameter so the
    # test cannot inherit NaN/inf from uninitialised memory.
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_(0.0, 0.02)
    positions = torch.arange(5)
    hidden = torch.randn(5, config.hidden_size)

    out, residual = layer(positions, hidden, None)

    # HF Llama order: residual = x; norm(x); attn; residual += attn;
    # post_norm(residual); mlp; residual += mlp.
    ref_residual = hidden
    ref = layer.self_attn(positions, layer.input_layernorm(hidden))
    ref = ref_residual + ref
    ref_residual = ref
    ref = layer.post_attention_layernorm(ref)
    ref = layer.mlp(ref)
    ref = ref_residual + ref

    assert torch.allclose(out + residual, ref, atol=1e-6)
    # The old residual = hidden initialisation produced 2x here.
    assert not torch.allclose(residual, 2 * hidden)
