"""Phase 3 engine wiring contract (skips if stage_runner.py not landed).

Tests use unittest.mock so no GPU / triton needed. If stage_runner.py
isn't there yet (Phase 3 hasn't landed), tests skip cleanly.
"""

from __future__ import annotations

import sys
from unittest import mock

import pytest


def _get_stage_runner():
    """Lazy import — only runs inside test functions, not at collection time.

    ``StageRunner`` lives in ``nanovllm_omni.backend.torch_runner``
    (canonical home; the historical re-exports through ``_engine`` were removed
    in review Step 1, and ``_engine`` itself was renamed to ``stage`` in the
    following refactor).
    """
    try:
        from nanovllm_omni.backend.torch_runner import StageRunner

        return StageRunner
    except Exception:
        return None


def test_stage_runner_exposed() -> None:
    stage_runner = _get_stage_runner()
    if stage_runner is None:
        pytest.skip("stage_runner.py not importable")
    assert (
        stage_runner is not None
    ), "Expected StageRunner in stage_runner (ADR-002: per-stage runner)"


def test_stage_runner_lifecycle_methods() -> None:
    """StageRunner must expose set_context / forward / reset_context."""
    stage_runner = _get_stage_runner()
    if stage_runner is None:
        pytest.skip("stage_runner.py not importable")
    for name in ("set_context", "forward", "reset_context"):
        assert hasattr(stage_runner, name), f"StageRunner missing method {name!r}"
        assert callable(getattr(stage_runner, name)), f"StageRunner.{name} is not callable"
    assert not hasattr(stage_runner, "sample"), "sampling belongs to the Sampler contract"


def test_stage_runner_constructs_with_mocked_runner(monkeypatch) -> None:
    """StageRunner.__init__ accepts (model_class, config, rank=0).

    We mock ModelRunner so the constructor never hits CUDA / triton.
    """
    stage_runner_cls = _get_stage_runner()
    if stage_runner_cls is None:
        pytest.skip("stage_runner.py not importable")

    fake_mr = mock.MagicMock(name="ModelRunner")
    fake_mr.return_value.run_model = mock.MagicMock(
        return_value=mock.MagicMock(name="logits"),
    )
    fake_sampler = mock.MagicMock()
    fake_sampler.Sampler = mock.MagicMock(name="Sampler")
    monkeypatch.setitem(
        sys.modules, "nanovllm.engine.model_runner", mock.MagicMock(ModelRunner=fake_mr)
    )
    monkeypatch.setitem(sys.modules, "nanovllm.layers.sampler", fake_sampler)

    model_class = mock.MagicMock(name="ModelClass")
    config = mock.MagicMock(name="Config")

    runner = stage_runner_cls(model_class, config, rank=0)

    assert runner is not None
    assert fake_mr.called, "StageRunner.__init__ did not invoke ModelRunner"


def test_forward_calls_underlying_runner(monkeypatch) -> None:
    """StageRunner.forward delegates to ModelRunner.run_model."""
    stage_runner_cls = _get_stage_runner()
    if stage_runner_cls is None:
        pytest.skip("stage_runner.py not importable")

    fake_mr = mock.MagicMock(name="ModelRunner")
    fake_mr.return_value.run_model = mock.MagicMock(
        return_value=mock.MagicMock(name="logits"),
    )
    fake_sampler = mock.MagicMock()
    fake_sampler.Sampler = mock.MagicMock(name="Sampler")
    monkeypatch.setitem(
        sys.modules, "nanovllm.engine.model_runner", mock.MagicMock(ModelRunner=fake_mr)
    )
    monkeypatch.setitem(sys.modules, "nanovllm.layers.sampler", fake_sampler)

    model_class = mock.MagicMock(name="ModelClass")
    config = mock.MagicMock(name="Config")

    runner = stage_runner_cls(model_class, config, rank=0)
    inner = runner.model_runner

    out = runner.forward(
        input_ids=mock.MagicMock(name="input_ids"),
        positions=mock.MagicMock(name="positions"),
        is_prefill=False,
    )
    assert out is not None
    assert inner.run_model.called, "StageRunner.forward did not route to ModelRunner.run_model"
