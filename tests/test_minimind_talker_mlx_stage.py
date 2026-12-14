"""The MLX talker runner owns the dense decode; the stage must not use its internals."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from nanovllm_omni.config.params import SamplingParams  # noqa: E402
from nanovllm_omni.engine.stage_engine import StageRequest  # noqa: E402
from nanovllm_omni.models.minimind_omni.stage_processors import TalkerInputPayload  # noqa: E402
from nanovllm_omni.models.minimind_omni.talker_stage import TalkerStage  # noqa: E402


class _FakeMlxRunner:
    supports_batched_dense = False

    def generate(self, request):
        assert request.start_pos == 1
        assert request.num_steps == 2
        return [[1, 2, 3, 4, 5, 6, 7, 8]]


def test_mlx_dense_talker_runs_through_generate() -> None:
    """No ``_device`` / ``_logits`` on the MLX runner: step must use generate()."""
    stage = TalkerStage(
        None,
        SimpleNamespace(
            max_num_seqs=4,
            extra={"backend": "mlx"},
            dtype="float16",
            model="m",
            device="cpu",
        ),
    )
    assert stage.max_num_seqs == 4
    assert stage.args is not None
    fake = _FakeMlxRunner()
    stage._ensure_runner = lambda: fake  # type: ignore[method-assign]
    payload = TalkerInputPayload(
        input_ids=torch.zeros(1, 3, dtype=torch.long),
        bridge_states=torch.zeros(1, 3, 8),
        text_token_ids=(1, 2),
        prompt_token_ids=(1,),
        metadata={"start_pos": 1, "num_steps": 2},
    )
    stage.add_request(StageRequest("r", payload, SamplingParams(extra={"audio_temperature": 0.2})))

    finished = stage.step()

    assert [request_id for request_id, _ in finished] == ["r"]
    assert finished[0][1].audio_codes.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]


def test_talker_runners_declare_dense_batch_support() -> None:
    pytest.importorskip("mlx")

    from nanovllm_omni.models.minimind_omni.talker_mlx_runner import MlxTalkerRunner
    from nanovllm_omni.models.minimind_omni.talker_torch import TorchTalkerRunner

    assert MlxTalkerRunner.supports_batched_dense is False
    assert TorchTalkerRunner.supports_batched_dense is True
