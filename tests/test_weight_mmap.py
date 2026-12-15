"""Mapped safetensors stay unrealized until the first forward. ADR 0029."""

from __future__ import annotations

import os

import pytest

from nanovllm_omni.backend.mlx_weights import load_mapped_weights

MLX_THINKER = os.path.expanduser("~/models/minimind-3o/mlx-thinker")
SMOLVLM = os.path.expanduser("~/models/smolvlm-500m-instruct")


def test_realize_once_marks_the_module_instead_of_its_id() -> None:
    mx = pytest.importorskip("mlx.core")
    from nanovllm_omni.backend.mlx_weights import realize_once

    class _Model:
        def __init__(self) -> None:
            self.calls = 0
            self.value = mx.zeros((4,))

        def parameters(self) -> dict[str, object]:
            self.calls += 1
            return {"value": self.value}

    model = _Model()

    realize_once(model)
    realize_once(model)

    assert model.calls == 1
    assert model._params_realized is True


def test_text_prefill_leaves_the_vision_tower_mapped() -> None:
    """A text step realizes the language model only. Logits stay exact."""
    mx = pytest.importorskip("mlx.core")
    if not os.path.isdir(SMOLVLM):
        pytest.skip(f"SmolVLM weights not found at {SMOLVLM}")
    from mlx.utils import tree_flatten
    from mlx_vlm.models.cache import BatchKVCache
    from mlx_vlm.utils import load as mlx_vlm_load

    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig
    from nanovllm_omni.models.smolvlm.vlm_mlx import SmolVlmMlxFamily

    base = mx.get_active_memory()
    runner = MlxBackend().make_stage_runner(
        object, MlxConfig(model_path=SMOLVLM), family=SmolVlmMlxFamily()
    )
    token_ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    runner._left_padding = [0]
    runner._cache = None

    logits = runner.forward(token_ids, None, True)
    mx.eval(logits)
    active = mx.get_active_memory() - base
    full = sum(array.nbytes for _, array in tree_flatten(runner._model.parameters()))

    assert full - active > 64 * 2**20

    eager, _processor = mlx_vlm_load(SMOLVLM, lazy=False)
    eager.set_dtype(mx.float16)
    mx.eval(eager.parameters())
    cache = [BatchKVCache([0]) for _ in range(len(eager.language_model.layers))]
    eager_logits = eager.language_model(token_ids, cache=cache).logits[:, -1, :]
    mx.eval(eager_logits)

    difference = float(mx.max(mx.abs(logits - eager_logits)).item())
    assert difference == 0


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
