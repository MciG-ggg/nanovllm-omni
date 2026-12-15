"""The thinker stage reads the bench's CUDA-Graph knob.

``--use-thinker-cuda-graph`` reaches the stage as
``OmniEngineArgs.extra["use_thinker_cuda_graph"]`` (unknown kwargs land
in ``extra``). The stage turns it into the fork ``Config``'s
``enforce_eager``: graph by default (3.8x on RTX 3050 with byte-identical
output, ADR-0005 amendment 2026-10-30), eager when the bench asks for the
comparison cell.

The fork layers are heavy, so the stage is built with the two fork
touch points stubbed: ``get_backend`` (returns the config the stage
mutates and the runner that owns the GPU model) and ``_ensure_dist``
(needs a process group).
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from nanovllm_omni.backend.ar_execution import PagedARExecution
from nanovllm_omni.models.minimind_omni import stage as stage_mod


def _fake_backend(config: SimpleNamespace, captured: dict | None = None) -> SimpleNamespace:
    def make_config(model_path, **kwargs):
        if captured is not None:
            captured.update(kwargs)
        return config

    return SimpleNamespace(
        name="torch",
        capabilities=SimpleNamespace(
            paged_kv=True,
            process_group=False,
            graph_capture=True,
            device_kwarg=False,
            array_framework="torch",
        ),
        make_config=make_config,
        make_stage_runner=lambda model_class, config: SimpleNamespace(
            model_class=model_class, config=config
        ),
        make_ar_execution=lambda: PagedARExecution(mixed_batch=True),
    )


def _build_stage(monkeypatch: pytest.MonkeyPatch, extra: dict) -> object:
    config = SimpleNamespace(enforce_eager=None)
    monkeypatch.setattr(
        "nanovllm_omni.models.minimind_omni.bundle._resolve_snapshot", lambda model: model
    )
    monkeypatch.setattr(stage_mod, "get_backend", lambda *a, **k: _fake_backend(config))
    monkeypatch.setattr(stage_mod, "_ensure_dist", lambda: None)
    monkeypatch.setattr(stage_mod, "resolve_model_path", lambda backend, path, role: path)
    args = SimpleNamespace(model="/tmp/model", device="cpu", extra=extra)
    thinker = stage_mod.ThinkerStage(deploy=None, args=args)
    return thinker, config


def _captured_stage_kwargs(monkeypatch: pytest.MonkeyPatch, extra: dict) -> dict:
    """Build the stage and return the fork ``Config`` kwargs it asked for."""
    config = SimpleNamespace(enforce_eager=None)
    seen: dict = {}
    monkeypatch.setattr(
        "nanovllm_omni.models.minimind_omni.bundle._resolve_snapshot", lambda model: model
    )
    monkeypatch.setattr(stage_mod, "get_backend", lambda *a, **k: _fake_backend(config, seen))
    monkeypatch.setattr(stage_mod, "_ensure_dist", lambda: None)
    monkeypatch.setattr(stage_mod, "resolve_model_path", lambda backend, path, role: path)
    args = SimpleNamespace(model="/tmp/model", device="cpu", extra=extra)
    stage_mod.ThinkerStage(deploy=None, args=args)
    return seen


def test_thinker_uses_the_graph_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    thinker, config = _build_stage(monkeypatch, {})

    assert thinker.config.enforce_eager is False


def test_thinker_eager_flag_selects_the_comparison_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thinker, config = _build_stage(monkeypatch, {"use_thinker_cuda_graph": False})

    assert thinker.config.enforce_eager is True


def test_thinker_captures_only_the_single_request_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raising the cap alone does not change the bs=1 bytes.

    The fork captures 1/2/4/8 into one shared pool, but the pool is not
    what moves the bytes: the default dynamo cache (8) evicts the bs=1
    RMS reduction once the larger buckets compile. Raising
    ``torch._dynamo.config.cache_size_limit`` (64 measured) makes the
    cap=8 bs=1 output byte-identical to cap=1: same pool, same buckets,
    only the cache differs (ADR-0012, 2026-12-12 复验更正).
    """
    kwargs = _captured_stage_kwargs(monkeypatch, {})

    assert kwargs["max_capture_bs"] == 1


def test_thinker_capture_bucket_cap_is_overridable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs = _captured_stage_kwargs(monkeypatch, {"thinker_max_capture_bs": 8})

    assert kwargs["max_capture_bs"] == 8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
