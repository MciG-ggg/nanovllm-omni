"""Talker batching parity: one bs=2 batch must equal two sequential runs, byte for byte.

The gate is the same shape as ``tests/test_minimind_graph_parity.py``: the
batched path may not move the output bits. It is written against the batched
entry that ``engine/batched_stage.py`` provides (``add_request`` / ``step`` /
``has_pending``), so it is red until the talker actually shares a batch.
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


def _stage(model_dir: str) -> object:
    from nanovllm_omni.models.minimind_omni.talker_stage import TalkerStage

    class _Args:
        model = model_dir
        device = "cpu"
        dtype = "float16"
        extra = {"talker_impl": "rewritten", "talker_kv": "dense"}

    return TalkerStage(deploy=None, args=_Args())


def _drive_batch(stage: object, requests: list[tuple[str, object, object]]) -> list[object]:
    """Push requests through the stage queue and collect the finished outputs."""
    for request_id, payload, sampling in requests:
        stage.add_request(StageRequest(request_id, payload, sampling))
    results: dict[str, object] = {}
    for _ in range(10_000):
        for request_id, output in stage.step():
            results[request_id] = output
        if not stage.has_pending():
            break
    else:
        raise AssertionError("the batched stage never drained")
    missing = [request_id for request_id, _, _ in requests if request_id not in results]
    assert not missing, f"requests never finished: {missing}"
    return [results[request_id] for request_id, _, _ in requests]


def test_talker_bs2_matches_two_sequential_runs() -> None:
    """Same seeds, same bridge rows: a shared batch may not move the codes."""
    model_dir = _require_checkpoint()
    from nanovllm_omni.models.minimind_omni.talker import TalkerConfig

    hidden = TalkerConfig.from_checkpoint(model_dir).talker_hidden_size
    length = PROMPT_LEN + NUM_STEPS
    first = _payload(_bridge(1, length, hidden))
    second = _payload(_bridge(2, length, hidden))
    seeds = [_Sampling(0), _Sampling(1)]

    sequential_stage = _stage(model_dir)
    sequential = [sequential_stage(first, seeds[0]), sequential_stage(second, seeds[1])]

    batched_stage = _stage(model_dir)
    batched = _drive_batch(
        batched_stage,
        [("a", first, seeds[0]), ("b", second, seeds[1])],
    )

    for index, (one, other) in enumerate(zip(sequential, batched, strict=True)):
        left = one.audio_codes.numpy().tobytes()
        right = other.audio_codes.numpy().tobytes()
        assert left == right, (
            f"request {index}: batched audio codes differ from the sequential run "
            f"({one.audio_codes.shape[0]} frames vs {other.audio_codes.shape[0]})"
        )

    histogram = getattr(batched_stage, "batch_size_histogram", None)
    assert histogram is not None, (
        "the stage never reported a batch-size histogram: engine/batched_stage.py "
        "is not implemented, so the two requests were served one at a time"
    )
    assert max(histogram) >= 2, (
        f"the two requests never shared a batch (histogram {dict(histogram)}); "
        "a sequential fallback would pass the byte check without batching"
    )
