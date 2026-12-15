"""Backend registry and stage-wiring contracts (no GPU / triton needed).

The registry must stay importable without either array framework: the
torch backend pulls in the fork's triton kernels and the MLX backend
pulls in ``mlx``, so both load inside their own module's methods.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from nanovllm_omni.backend import StageRunner as StageRunnerProtocol
from nanovllm_omni.backend import available_backends, get_backend

REPO = Path(__file__).resolve().parents[1]


def test_registry_lists_both_backends() -> None:
    assert {"torch", "mlx"} <= set(available_backends())


def test_torch_capabilities() -> None:
    caps = get_backend("torch").capabilities

    assert caps.paged_kv is True
    assert caps.process_group is True
    assert caps.graph_capture is True
    assert caps.array_framework == "torch"


def test_mlx_capabilities() -> None:
    caps = get_backend("mlx").capabilities

    assert caps.paged_kv is False
    assert caps.process_group is False
    assert caps.graph_capture is False
    assert caps.array_framework == "mlx"


def test_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("does-not-exist")


def test_default_backend_is_torch() -> None:
    assert get_backend().name == "torch"


def test_registry_import_does_not_load_a_framework() -> None:
    code = (
        "import sys\n"
        "import nanovllm_omni.backend\n"
        "print('torch' in sys.modules, 'mlx' in sys.modules)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
    )

    assert result.stdout.split() == ["False", "False"]


def test_mlx_vlm_is_not_a_registered_backend() -> None:
    """SmolVLM reuses the MLX hardware backend; the pseudo-backend is gone."""
    code = (
        "from nanovllm_omni.backend import available_backends\n"
        "assert 'mlx-vlm' not in available_backends(), available_backends()\n"
        "from nanovllm_omni.config.params import OmniEngineArgs\n"
        "try:\n"
        "    OmniEngineArgs('smolvlm', backend='mlx-vlm')\n"
        "except ValueError as exc:\n"
        "    assert \"use 'mlx'\" in str(exc), exc\n"
        "else:\n"
        "    raise SystemExit('expected ValueError')\n"
    )

    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO)


def test_backends_select_their_ar_execution() -> None:
    from nanovllm_omni.backend.ar_execution import DenseARExecution, PagedARExecution

    torch_execution = get_backend("torch").make_ar_execution()
    mlx_execution = get_backend("mlx").make_ar_execution()

    assert isinstance(torch_execution, PagedARExecution)
    assert torch_execution.scheduler_mixed_batch is True
    assert isinstance(mlx_execution, DenseARExecution)
    assert mlx_execution.scheduler_mixed_batch is False


def test_ascend_backend_keeps_the_two_phase_schedule() -> None:
    from nanovllm_omni.backend.ascend_backend import AscendBackend

    execution = AscendBackend().make_ar_execution()

    assert execution.scheduler_mixed_batch is False


def test_engine_stage_runner_satisfies_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model_runner = mock.MagicMock(name="ModelRunner")
    monkeypatch.setitem(
        sys.modules,
        "nanovllm.engine.model_runner",
        mock.MagicMock(ModelRunner=fake_model_runner),
    )
    monkeypatch.setitem(
        sys.modules,
        "nanovllm.layers.sampler",
        mock.MagicMock(Sampler=mock.MagicMock()),
    )

    from nanovllm_omni.backend.torch_runner import StageRunner

    runner = StageRunner(model_class=object, config=object())

    assert isinstance(runner, StageRunnerProtocol)


def test_stage_runner_protocol_is_structural() -> None:
    required = {
        "set_context",
        "reset_context",
        "prepare_prefill",
        "prepare_decode",
        "prepare_step",
        "select_sample_logits",
        "filter_cache_rows",
        "prepare_sample",
        "forward",
        "sample",
    }
    assert required <= set(dir(StageRunnerProtocol))
    assert "model" in dir(StageRunnerProtocol)
    assert "config" in StageRunnerProtocol.__annotations__
    assert "model_runner" not in dir(StageRunnerProtocol)


def test_ar_stage_runs_with_only_the_declared_runner_and_backend_methods() -> None:
    """Minimal stubs implementing only the Protocols drive a full AR step.

    Any call to an undeclared runner/backend/host method raises AttributeError
    instead of hiding behind a source-string check.
    """
    import torch

    from nanovllm_omni.backend.base import BackendCapabilities
    from nanovllm_omni.engine.ar_stage import ARRequest, ARStage
    from nanovllm_omni.engine.stage_engine import StageRequest

    class _MinimalRunner:
        config = mock.MagicMock()
        model = mock.MagicMock()

        def __init__(self) -> None:
            self.config.max_num_seqs = 4
            self.config.max_num_batched_tokens = 64
            self.config.eos = 99
            self.config.kvcache_block_size = 4
            self.config.num_kvcache_blocks = 8
            self._seqs: list = []

        def set_context(self, is_prefill: bool, **kwargs: object) -> None:
            pass

        def reset_context(self) -> None:
            pass

        def prepare_prefill(self, seqs: list) -> tuple[torch.Tensor, None]:
            self._seqs = list(seqs)
            ids = [tok for seq in seqs for tok in seq.token_ids]
            return torch.tensor(ids, dtype=torch.long), None

        def prepare_decode(self, seqs: list) -> tuple[torch.Tensor, None]:
            self._seqs = list(seqs)
            return torch.tensor([seq.last_token for seq in seqs], dtype=torch.long), None

        def prepare_step(self, seqs: list) -> tuple[torch.Tensor, None, bool]:
            if all((not seq.is_prefill) and seq.num_scheduled_tokens == 1 for seq in seqs):
                ids, positions = self.prepare_decode(seqs)
                return ids, positions, False
            ids, positions = self.prepare_prefill(seqs)
            return ids, positions, True

        def select_sample_logits(self, seqs: list, logits: torch.Tensor) -> torch.Tensor:
            return logits

        def prepare_sample(self, seqs: list) -> torch.Tensor:
            return torch.tensor([seq.temperature for seq in seqs], dtype=torch.float32)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: object,
            is_prefill: bool,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return torch.zeros((len(self._seqs), 8), dtype=torch.float32)

        def sample(
            self, logits: torch.Tensor, temperatures: torch.Tensor, sampler=None
        ) -> torch.Tensor:
            if sampler is not None:
                return sampler(logits, temperatures)
            return logits.argmax(dim=-1)

        def filter_cache_rows(self, batch_indices: list[int]) -> None:
            pass

    class _MinimalBackend:
        name = "minimal"
        device = "cpu"
        dtype = "float32"
        capabilities = BackendCapabilities()

        def make_config(self, model_path: str, **kwargs: object) -> object:
            return mock.MagicMock()

        def make_stage_runner(self, model_class: type, config: object) -> _MinimalRunner:
            return _MinimalRunner()

        def make_ar_execution(self) -> object:
            from nanovllm_omni.backend.ar_execution import PagedARExecution

            return PagedARExecution(mixed_batch=True)

    class _MinimalStage(ARStage):
        def prepare_ar_request(self, payload: object, sampling: object) -> ARRequest:
            return ARRequest([1, 2], max_tokens=2, temperature=0.0)

        def format_ar_output(self, request: object, state: object) -> list[int]:
            return list(state.generated)

    backend = _MinimalBackend()
    stage = _MinimalStage()
    stage._init_ar(
        backend.make_stage_runner(object, backend.make_config("unused")),
        execution=backend.make_ar_execution(),
        eos_id=None,
    )
    stage.add_request(StageRequest("r", "prompt", None))

    finished: list[tuple[str, list[int]]] = []
    while stage.has_pending():
        finished.extend(stage.step())

    assert finished == [("r", [0, 0])]


def test_paged_execution_uses_only_declared_host_methods() -> None:
    """An ARStepHost stub declared by the Protocol is enough for one step."""
    from nanovllm_omni.backend.ar_execution import PagedARExecution

    class _MinimalHost:
        runner = mock.MagicMock()
        scheduler = mock.MagicMock()
        states: dict = {}

        def request_embeds(self, seq: object) -> None:
            return None

        def embed_tokens(self, token_ids: object) -> object:
            raise AssertionError("text-only step must not call embed_tokens")

        def custom_sampler(self, seqs: list) -> None:
            return None

        def advance_states(self, seqs, token_ids, is_prefill, logits, *, per_sequence_decode):
            return token_ids

        def take_finished(self, seqs: list) -> list:
            return []

        def on_forward(self, seqs: list, is_prefill: bool) -> None:
            pass

    import torch

    host = _MinimalHost()
    host.runner.prepare_step.return_value = (
        torch.tensor([1, 2]),
        None,
        True,
    )
    host.runner.prepare_sample.return_value = torch.tensor([1.0])
    host.runner.forward.return_value = torch.zeros((2, 8))
    host.runner.select_sample_logits.return_value = torch.zeros((1, 8))
    host.runner.sample.return_value = torch.tensor([3])
    seq = mock.MagicMock()
    seq.num_cached_tokens = 0
    seq.num_scheduled_tokens = 2
    seq.is_prefill = True

    finished = PagedARExecution(mixed_batch=True).step(host, [seq])

    assert finished == []
    host.runner.sample.assert_called_once()
