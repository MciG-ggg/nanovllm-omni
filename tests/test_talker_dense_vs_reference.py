"""Dense ``advance`` against the generate path it does not call.

``TalkerStage.__call__`` goes to ``TorchTalkerRunner.generate``. Dense
``step`` does not: it samples in ``advance``. Windowed ``step`` still uses
``__call__``, so the same bytes are also the ADR 0022 windowed-vs-dense gate.
"""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from nanovllm_omni.engine.stage_engine import StageRequest  # noqa: E402
from nanovllm_omni.models.minimind_omni.stage_processors import (  # noqa: E402
    TalkerInputPayload,
)

MODEL = os.environ.get("MINIMIND_MODEL_DIR", os.path.expanduser("~/models/minimind-3o"))
PROMPT_LEN = 8
NUM_STEPS = 12


def _require_checkpoint() -> str:
    if not os.path.isfile(os.path.join(MODEL, "pytorch_model.bin")):
        pytest.skip(f"checkpoint not found at {MODEL}")
    return MODEL


def _bridge(seed: int, length: int, hidden: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(length, hidden, generator=generator).to(torch.float16)


def _payload(bridge: torch.Tensor) -> TalkerInputPayload:
    length = bridge.shape[-2]
    return TalkerInputPayload(
        input_ids=torch.zeros(length, dtype=torch.long),
        bridge_states=bridge,
        text_token_ids=tuple(range(length)),
        prompt_token_ids=tuple(range(PROMPT_LEN)),
        output_token_ids=tuple(range(PROMPT_LEN, length)),
        metadata={"start_pos": PROMPT_LEN, "num_steps": NUM_STEPS},
    )


class _Sampling:
    """Only the two fields ``TalkerStage`` reads."""

    def __init__(self, seed: int) -> None:
        self.extra = {"audio_temperature": 0.2}
        self.seed = seed


def _stage(model_dir: str, kv: str) -> object:
    from nanovllm_omni.models.minimind_omni.talker_stage import TalkerStage

    class _Args:
        model = model_dir
        device = "cpu"
        dtype = "float32"
        extra = {"talker_impl": "rewritten", "talker_kv": kv}

    return TalkerStage(deploy=None, args=_Args())


def _codes_from_step(stage: object, payload: object, sampling: object) -> bytes:
    """One dense request through ``step``, which samples in ``advance``."""
    stage.add_request(StageRequest("a", payload, sampling))
    finished: list[object] = []
    for _ in range(10_000):
        finished.extend(output for _request_id, output in stage.step())
        if not stage.has_pending():
            break
    else:
        raise AssertionError("the dense stage never drained")
    assert len(finished) == 1, f"expected one finished request, got {len(finished)}"
    return finished[0].audio_codes.numpy().tobytes()


def _codes_from_call(stage: object, payload: object, sampling: object) -> bytes:
    """``__call__`` must stay on ``runner.generate`` and out of ``advance``."""

    def _refuse_advance(states: object, result: object) -> list[str]:
        raise AssertionError("reference path entered advance()")

    stage.advance = _refuse_advance
    output = stage(payload, sampling)
    return output.audio_codes.numpy().tobytes()


def test_dense_advance_matches_generate_and_windowed() -> None:
    """Same bridge and seed: ``advance`` matches ``generate``, including windowed KV."""
    model_dir = _require_checkpoint()
    from nanovllm_omni.models.minimind_omni.talker import TalkerConfig

    hidden = TalkerConfig.from_checkpoint(model_dir).talker_hidden_size
    payload = _payload(_bridge(1, PROMPT_LEN + NUM_STEPS, hidden))
    sampling = _Sampling(0)

    advanced = _codes_from_step(_stage(model_dir, "dense"), payload, sampling)
    generated = _codes_from_call(_stage(model_dir, "dense"), payload, sampling)
    windowed = _codes_from_call(_stage(model_dir, "windowed"), payload, sampling)

    assert advanced == generated, "dense advance() audio codes differ from dense runner.generate()"
    assert advanced == windowed, (
        "ADR 0022: dense advance() audio codes differ from windowed runner.generate()"
    )
