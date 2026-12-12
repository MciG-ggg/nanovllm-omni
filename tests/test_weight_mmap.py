"""Mapped safetensors stay unrealized until the first forward. ADR 0029."""

from __future__ import annotations

import os

import pytest

from nanovllm_omni.serving.weights import load_mapped_weights

MLX_THINKER = os.path.expanduser("~/models/minimind-3o/mlx-thinker")


def test_a_mapped_safetensor_is_not_resident_until_eval(tmp_path) -> None:
    mx = pytest.importorskip("mlx.core")

    payload = mx.ones((1024, 1024), dtype=mx.float16)
    mx.eval(payload)
    path = tmp_path / "weights.safetensors"
    mx.save_safetensors(str(path), {"weight": payload})
    before = mx.get_active_memory()

    loaded = load_mapped_weights(str(path))

    assert mx.get_active_memory() - before < payload.nbytes
    mx.eval(loaded["weight"])
    assert bool(mx.all(loaded["weight"] == payload).item())


def test_thinker_prefill_matches_an_eager_load() -> None:
    mx = pytest.importorskip("mlx.core")
    if not os.path.isdir(MLX_THINKER):
        pytest.skip(f"mlx thinker weights not found at {MLX_THINKER}")
    from mlx_lm.models.cache import BatchKVCache
    from mlx_lm.utils import load as mlx_load

    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig

    eager, _tokenizer = mlx_load(MLX_THINKER, lazy=False)
    eager.set_dtype(mx.float16)
    mx.eval(eager.parameters())
    before = mx.get_active_memory()
    runner = MlxBackend().make_stage_runner(object, MlxConfig(model_path=MLX_THINKER))
    file_bytes = os.path.getsize(os.path.join(MLX_THINKER, "model.safetensors"))
    assert mx.get_active_memory() - before < file_bytes
    token_ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    runner._left_padding = [0]
    runner._cache = None

    lazy_logits = runner.forward(token_ids, None, True)
    cache = [BatchKVCache([0]) for _ in range(len(eager.layers))]
    eager_logits = eager(token_ids, cache=cache)[:, -1, :]
    mx.eval(lazy_logits, eager_logits)

    difference = float(mx.max(mx.abs(lazy_logits - eager_logits)).item())
    assert difference == 0
