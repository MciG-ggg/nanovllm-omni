"""ARStage + SmolVLM continuous batching, chunked prefill, and prefix-cache isolation."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nanovllm_omni.backend.ar_execution import PagedARExecution
from nanovllm_omni.config.params import OmniEngineArgs, SamplingParams
from nanovllm_omni.engine.ar_stage import ARRequest, ARStage
from nanovllm_omni.engine.stage_engine import StageEngine, StageRequest
from nanovllm_omni.models.minimind_omni.stage import ThinkerStage
from nanovllm_omni.models.minimind_omni.talker_stage import TalkerStage
from nanovllm_omni.models.smolvlm.stage import SmolVLMStage

_GENERATED_COUNTS: list[int] = []

if importlib.util.find_spec("torch") is None:
    pytest.skip("torch is not installed", allow_module_level=True)
torch = importlib.import_module("torch")

MODEL_DIR = os.environ.get(
    "SMOLVLM_MLX_MODEL_DIR", os.path.expanduser("~/models/smolvlm-500m-instruct")
)


class _FakeEmbedTokens:
    """Deterministic text embedding: row ``[token_id, 0.0]``."""

    def __call__(self, token_ids: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((token_ids.shape[0], 2), dtype=torch.float32)
        out[:, 0] = token_ids.to(torch.float32)
        return out


class _FakeTorchRunner:
    """Fake AR StageRunner recording mixed/chunked spans and inputs_embeds."""

    def __init__(
        self,
        *,
        vocab: int = 32,
        max_num_seqs: int = 8,
        budget: int = 64,
        block_size: int = 4,
        num_blocks: int = 32,
    ) -> None:
        self.config = SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=budget,
            eos=31,
            kvcache_block_size=block_size,
            num_kvcache_blocks=num_blocks,
        )
        self.model = SimpleNamespace(
            model=SimpleNamespace(text_model=SimpleNamespace(embed_tokens=_FakeEmbedTokens()))
        )
        self.vocab = vocab
        self.prefill_sizes: list[int] = []
        self.decode_sizes: list[int] = []
        self.embeds_seen: list[torch.Tensor | None] = []
        self.step_spans: list[list[tuple[int, int, bool]]] = []
        self._seqs: list = []

    def reset_context(self) -> None:
        pass

    def prepare_prefill(self, seqs: list) -> tuple[torch.Tensor, None]:
        self._seqs = list(seqs)
        self.prefill_sizes.append(len(seqs))
        ids = []
        spans = []
        for seq in seqs:
            start = seq.num_cached_tokens
            width = seq.num_scheduled_tokens
            ids.extend(seq[start : start + width])
            spans.append((start, width, seq.is_prefill))
        self.step_spans.append(spans)
        return torch.tensor(ids, dtype=torch.long), None

    def prepare_decode(self, seqs: list) -> tuple[torch.Tensor, None]:
        self._seqs = list(seqs)
        self.decode_sizes.append(len(seqs))
        ids = [seq.last_token for seq in seqs]
        self.step_spans.append([(seq.num_cached_tokens, 1, False) for seq in seqs])
        return torch.tensor(ids, dtype=torch.long), None

    def prepare_step(self, seqs: list) -> tuple[torch.Tensor, None, bool]:
        if all((not seq.is_prefill) and seq.num_scheduled_tokens == 1 for seq in seqs):
            ids, pos = self.prepare_decode(seqs)
            return ids, pos, False
        ids, pos = self.prepare_prefill(seqs)
        return ids, pos, True

    def select_sample_logits(self, seqs: list, logits: torch.Tensor) -> torch.Tensor:
        return logits

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: object,
        is_prefill: bool,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.embeds_seen.append(None if inputs_embeds is None else inputs_embeds.clone())
        logits = torch.zeros((len(self._seqs), self.vocab))
        offset = 0
        for row, seq in enumerate(self._seqs):
            width = seq.num_scheduled_tokens if is_prefill else 1
            if inputs_embeds is not None:
                tag = int(round(float(inputs_embeds[offset + width - 1, 1].item())))
                target = (int(seq.token_ids[-1]) + tag + 1) % (self.vocab - 1)
            else:
                target = (int(seq.token_ids[-1]) + 1) % (self.vocab - 1)
            logits[row, target] = 50.0
            offset += width
        return logits


class _DummyARStage(ARStage):
    """Minimal ``ARStage`` test harness driven directly by ``ARRequest``."""

    def __init__(
        self, runner: _FakeTorchRunner, *, execution: PagedARExecution | None = None
    ) -> None:
        super().__init__()
        self._init_ar(
            runner,
            execution=execution or PagedARExecution(runner, mixed_batch=True),
            eos_id=runner.config.eos,
        )

    def prepare_ar_request(self, payload: object, sampling: object) -> ARRequest:
        assert isinstance(payload, ARRequest)
        return payload

    def format_ar_output(self, request: object, state: object) -> list[int]:
        return list(state.generated)

    def embed_tokens(self, token_ids):
        return self._runner.model.model.text_model.embed_tokens(token_ids)


def _drain(stage: ARStage) -> dict[str, list[int]]:
    results: dict[str, list[int]] = {}
    while stage.has_pending():
        for request_id, tokens in stage.step():
            results[request_id] = tokens
    return results


def test_flat_two_layer_stage_hierarchy() -> None:
    assert ARStage.__bases__ == (StageEngine,)
    assert SmolVLMStage.__bases__ == (ARStage,)
    assert ARStage in ThinkerStage.__bases__
    assert ARStage.__bases__ == (StageEngine,)
    assert TalkerStage.__bases__ == (StageEngine,)


def test_mid_stream_join_matches_serial_and_batches_decodes() -> None:
    req_a = ARRequest([1, 2, 3], max_tokens=5, temperature=0.0)
    req_b = ARRequest([7, 8], max_tokens=4, temperature=0.0)
    expected_a = _DummyARStage(_FakeTorchRunner())(req_a, None)
    expected_b = _DummyARStage(_FakeTorchRunner())(req_b, None)

    runner = _FakeTorchRunner()
    stage = _DummyARStage(runner)
    stage.add_request(StageRequest("a", req_a, None))
    stage.step()
    stage.add_request(StageRequest("b", req_b, None))
    results = _drain(stage)

    assert runner.prefill_sizes == [1, 2]
    assert 2 in runner.decode_sizes
    assert results["a"] == expected_a
    assert results["b"] == expected_b


def test_zero_temperature_stage_is_greedy_and_releases_sampler(monkeypatch) -> None:
    def unexpected(*args, **kwargs):
        raise AssertionError("greedy stage must not use multinomial")

    monkeypatch.setattr(torch, "multinomial", unexpected)
    stage = _DummyARStage(_FakeTorchRunner())
    generated = stage(ARRequest([1, 2, 3], max_tokens=3, temperature=0.0), None)
    assert len(generated) == 3
    assert len(stage._sampler) == 0
    assert stage._sampler._rng == {}


def test_drop_pending_releases_sampler_state() -> None:
    stage = _DummyARStage(_FakeTorchRunner())
    stage.add_request(
        StageRequest(
            "queued",
            ARRequest([1, 2], max_tokens=5, temperature=1.0, seed=1),
            None,
        )
    )
    stage.step()
    assert len(stage._sampler) == 1

    assert stage.drop_pending() == ["queued"]
    assert len(stage._sampler) == 0
    assert stage._sampler._rng == {}


def test_persistent_scheduler_hits_prefix_cache_across_sequential_text_requests() -> None:
    from nanovllm.engine.sequence import Sequence as ForkSequence

    orig_block_size = ForkSequence.block_size
    ForkSequence.block_size = 4
    try:
        runner = _FakeTorchRunner(budget=64, block_size=4, num_blocks=16)
        stage = _DummyARStage(runner)
        prompt = [1, 2, 3, 4, 5, 6]

        first = stage(ARRequest(prompt, max_tokens=2, temperature=0.0), None)
        second = stage(ARRequest(prompt, max_tokens=2, temperature=0.0), None)

        # First request computes all 6 tokens; second reuses block 0 (4 tokens) and computes 2.
        assert runner.step_spans[0] == [(0, 6, True)]
        assert runner.step_spans[2] == [(4, 2, True)]
        assert first == second
    finally:
        ForkSequence.block_size = orig_block_size


def test_chunked_multimodal_prefill_slices_embeds_and_never_starves_decode() -> None:
    runner = _FakeTorchRunner(budget=4, block_size=4, num_blocks=32)
    stage = _DummyARStage(runner)
    req_a = ARRequest([1, 2], max_tokens=6, temperature=0.0)
    image_embeds = torch.tensor([[float(i), 5.0] for i in range(7)], dtype=torch.float32)
    req_b = ARRequest([9] * 7, max_tokens=3, temperature=0.0, inputs_embeds=image_embeds)

    stage.add_request(StageRequest("a", req_a, None))
    stage.step()
    stage.add_request(StageRequest("b", req_b, None))
    results = _drain(stage)

    chunk_steps = runner.step_spans[1:4]
    assert [step[0][1] for step in chunk_steps] == [1, 1, 1]
    assert [step[1] for step in chunk_steps] == [(0, 3, True), (3, 3, True), (6, 1, True)]
    assert runner.embeds_seen[1] is not None
    assert runner.embeds_seen[1].shape == (4, 2)
    torch.testing.assert_close(runner.embeds_seen[1][1:], image_embeds[0:3])
    torch.testing.assert_close(runner.embeds_seen[2][1:], image_embeds[3:6])
    torch.testing.assert_close(runner.embeds_seen[3][1:], image_embeds[6:7])
    assert runner.embeds_seen[4] is None
    assert len(results["a"]) == 6
    assert len(results["b"]) == 3


def test_two_different_images_with_identical_token_ids_never_collide_in_prefix_cache() -> None:
    from nanovllm.engine.sequence import Sequence as ForkSequence

    orig_block_size = ForkSequence.block_size
    ForkSequence.block_size = 4
    try:
        runner = _FakeTorchRunner(budget=64, block_size=4, num_blocks=16)
        stage = _DummyARStage(runner)
        prompt = [10] * 8
        img_a = torch.tensor([[float(i), 1.0] for i in range(8)], dtype=torch.float32)
        img_b = torch.tensor([[float(i), 2.0] for i in range(8)], dtype=torch.float32)

        first = stage(ARRequest(prompt, max_tokens=2, temperature=0.0, inputs_embeds=img_a), None)
        second = stage(ARRequest(prompt, max_tokens=2, temperature=0.0, inputs_embeds=img_b), None)

        assert runner.step_spans[2] == [(0, 8, True)]
        torch.testing.assert_close(runner.embeds_seen[2], img_b)
        assert first[0] != second[0]
    finally:
        ForkSequence.block_size = orig_block_size


def test_preempted_image_request_recomputes_prompt_embeds_and_completion_tail() -> None:
    from nanovllm.engine.sequence import Sequence as ForkSequence

    orig_block_size = ForkSequence.block_size
    ForkSequence.block_size = 4
    try:
        img_a = torch.tensor([[float(i), 3.0] for i in range(6)], dtype=torch.float32)
        img_b = torch.tensor([[float(i), 4.0] for i in range(4)], dtype=torch.float32)
        req_a = ARRequest([1, 2, 3, 4, 5, 6], max_tokens=5, temperature=0.0, inputs_embeds=img_a)
        req_b = ARRequest([7, 8, 9, 10], max_tokens=5, temperature=0.0, inputs_embeds=img_b)

        ref_stage = _DummyARStage(_FakeTorchRunner(block_size=4, num_blocks=32))
        ref_stage.add_request(StageRequest("a", req_a, None))
        ref_stage.add_request(StageRequest("b", req_b, None))
        expected = _drain(ref_stage)

        stage = _DummyARStage(_FakeTorchRunner(block_size=4, num_blocks=4))
        stage.add_request(StageRequest("a", req_a, None))
        stage.add_request(StageRequest("b", req_b, None))
        saw_preempt = False
        results: dict[str, list[int]] = {}
        while stage.has_pending():
            for request_id, tokens in stage.step():
                results[request_id] = tokens
            for seq, rid in stage._request_ids.items():
                if rid == "b" and seq in stage._scheduler.waiting and seq.num_cached_tokens == 0:
                    saw_preempt = True

        assert saw_preempt
        assert results["a"] == expected["a"]
        assert results["b"] == expected["b"]
    finally:
        ForkSequence.block_size = orig_block_size


def test_ascend_backend_stays_on_two_phase_schedule() -> None:
    runner = _FakeTorchRunner()
    stage = _DummyARStage(runner, execution=PagedARExecution(runner, mixed_batch=False))
    stage.add_request(StageRequest("a", ARRequest([1, 2, 3], max_tokens=3, temperature=0.0), None))
    stage.step()
    stage.add_request(StageRequest("b", ARRequest([7, 8], max_tokens=2, temperature=0.0), None))
    results = _drain(stage)

    assert runner.prefill_sizes == [1, 1]
    assert 2 in runner.decode_sizes
    assert set(results) == {"a", "b"}


def test_deploy_yaml_512_reaches_the_fork_sequence_limit() -> None:
    from nanovllm_omni.config.registry import load_deploy_config
    from nanovllm_omni.engine.runner import PipelineRunner

    deploy = Path(__file__).resolve().parents[1] / "nanovllm_omni" / "deploy" / "smolvlm.yaml"
    defaults = load_deploy_config(deploy).stages[0].default_sampling_params
    sampling = PipelineRunner._stage_sampling(None, defaults, None)

    assert sampling.max_tokens == 512

    runner = _FakeTorchRunner()
    stage = object.__new__(SmolVLMStage)
    StageEngine.__init__(stage)
    stage.eos_token_id = 31
    stage.stage_runner = runner
    stage.processor = SimpleNamespace(batch_decode=lambda batch, skip_special_tokens=True: [""])
    stage.vlm = SimpleNamespace(
        encode=lambda prompt, images: (torch.tensor([[1, 2]]), None),
        merged_embeddings=lambda ids, pixels: None,
    )
    stage._init_ar(runner, execution=PagedARExecution(runner, mixed_batch=True), eos_id=31)

    prepared = stage.prepare_ar_request("fast", sampling)
    sequence = stage.enqueue_ar(prepared, "long")

    assert prepared.max_tokens == 512
    assert sequence.max_tokens == 512


def test_a_512_token_request_runs_to_512_tokens() -> None:
    # The fork Sequence default block size is 256; four blocks cover 512+ tokens.
    stage = _DummyARStage(_FakeTorchRunner(block_size=256, num_blocks=4))

    generated = stage(ARRequest([1, 2], max_tokens=512, temperature=0.0), None)

    assert len(generated) == 512


class _DeployMaxTokensStage(ARStage):
    """AR stage that runs ``sampling.max_tokens`` steps and records the count."""

    def __init__(self, deploy: Any, args: Any) -> None:
        super().__init__()
        runner = _FakeTorchRunner(vocab=32, block_size=256, num_blocks=64)
        self.stage_runner = runner
        self._init_ar(runner, execution=PagedARExecution(runner, mixed_batch=True), eos_id=None)

    def prepare_ar_request(self, payload: Any, sampling: Any) -> ARRequest:
        max_tokens = 512 if sampling is None else int(sampling.max_tokens)
        return ARRequest([1, 2], max_tokens=max_tokens, temperature=0.0)

    def format_ar_output(self, request: Any, state: Any) -> str:
        _GENERATED_COUNTS.append(len(state.generated))
        return f"generated={len(state.generated)}"


def _deploy_max_tokens_stage(deploy: Any, args: Any) -> Any:
    return _DeployMaxTokensStage(deploy, args)


def test_multimodal_dict_prompt_generates_the_deploy_512_tokens() -> None:
    from nanovllm_omni.config.registry import (
        PipelineConfig,
        StageConfig,
        StageExecutionType,
        load_deploy_config,
    )
    from nanovllm_omni.entrypoints.omni import Omni

    repo = Path(__file__).resolve().parents[1]
    pipeline = PipelineConfig(
        name="deploy_modal_check",
        stages=(
            StageConfig(
                0,
                "vlm",
                StageExecutionType.LLM_AR,
                ("tests.test_smolvlm_continuous_batching", "_deploy_max_tokens_stage"),
                is_terminal=True,
                final_output_type="text",
            ),
        ),
        default_deploy_config_name="smolvlm.yaml",
    )
    deploy = load_deploy_config(repo / "nanovllm_omni" / "deploy" / "smolvlm.yaml")
    omni = Omni("stub")
    omni._pipeline = pipeline
    omni._deploy = deploy
    _GENERATED_COUNTS.clear()

    out = omni.generate([{"prompt": "hi", "images": ["img"]}])[0]

    assert out.error is None
    assert _GENERATED_COUNTS == [512]


def test_smolvlm_stage_incremental_step_joins_stops_and_drops_cleanly() -> None:
    runner = _FakeTorchRunner()
    stage = object.__new__(SmolVLMStage)
    StageEngine.__init__(stage)
    stage.eos_token_id = 31
    stage.stage_runner = runner
    stage.processor = SimpleNamespace(
        batch_decode=lambda batch, skip_special_tokens=True: [
            " ".join(str(tok) for tok in batch[0])
        ]
    )
    stage.vlm = SimpleNamespace(
        encode=lambda prompt, images: (
            torch.tensor([[1, 2]] if prompt == "fast" else [[7, 8]]),
            None,
        ),
        merged_embeddings=lambda ids, pixels: None,
    )
    stage._init_ar(runner, execution=PagedARExecution(runner, mixed_batch=True), eos_id=31)

    stage.add_request(StageRequest("fast", "fast", SamplingParams(temperature=0.0, max_tokens=2)))
    assert stage.step() == []
    stage.add_request(
        StageRequest("slow", "slow", SamplingParams(temperature=0.0, max_tokens=6, stop=["11"]))
    )
    finished: list[tuple[str, str]] = []
    while stage.has_pending():
        finished.extend(stage.step())

    assert [rid for rid, _ in finished] == ["fast", "slow"]
    assert finished[0][1] == "3 4"
    assert finished[1][1] == "9 10 11"

    stage.add_request(StageRequest("x", "fast", SamplingParams(temperature=0.0, max_tokens=4)))
    stage.step()
    dropped = stage.drop_pending()
    assert dropped == ["x"]
    assert not stage.has_pending()
    assert len(stage._scheduler.block_manager.free_block_ids) == 32


@pytest.fixture(scope="module")
def mlx_smolvlm_stage() -> SmolVLMStage:
    pytest.importorskip("mlx")
    if not os.path.isdir(MODEL_DIR):
        pytest.skip(f"MLX SmolVLM weights not found at {MODEL_DIR}")
    args = OmniEngineArgs(
        model=MODEL_DIR,
        dtype="float16",
        device="cpu",
        max_num_seqs=4,
        extra={"backend": "mlx"},
    )
    return SmolVLMStage(deploy=None, args=args)


def test_real_mlx_smolvlm_continuous_batching_with_two_different_images(
    mlx_smolvlm_stage: SmolVLMStage,
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    red = pil_image.new("RGB", (512, 512), (200, 30, 30))
    blue = pil_image.new("RGB", (512, 512), (30, 30, 200))
    sp_red = SamplingParams(temperature=0.0, max_tokens=16, seed=0, extra={"images": [red]})
    sp_blue = SamplingParams(temperature=0.0, max_tokens=16, seed=0, extra={"images": [blue]})

    mlx_smolvlm_stage.add_request(StageRequest("red", "What colour is this image?", sp_red))
    mlx_smolvlm_stage.step()
    mlx_smolvlm_stage.add_request(StageRequest("blue", "What colour is this image?", sp_blue))
    outputs: dict[str, str] = {}
    while mlx_smolvlm_stage.has_pending():
        for request_id, text in mlx_smolvlm_stage.step():
            outputs[request_id] = text

    assert mlx_smolvlm_stage.batch_size_histogram[2] > 0
    assert "red" in outputs["red"].lower()
    assert "blue" in outputs["blue"].lower()


def test_real_mlx_smolvlm_simultaneous_image_and_text_prefill_batch(
    mlx_smolvlm_stage: SmolVLMStage,
) -> None:
    pil_image = pytest.importorskip("PIL.Image")
    red = pil_image.new("RGB", (512, 512), (200, 30, 30))
    sp_img = SamplingParams(temperature=0.0, max_tokens=16, seed=0, extra={"images": [red]})
    sp_txt = SamplingParams(temperature=0.0, max_tokens=16, seed=0)

    mlx_smolvlm_stage.add_request(StageRequest("img", "What colour is this image?", sp_img))
    mlx_smolvlm_stage.add_request(StageRequest("txt", "Say hello.", sp_txt))
    outputs: dict[str, str] = {}
    while mlx_smolvlm_stage.has_pending():
        for request_id, text in mlx_smolvlm_stage.step():
            outputs[request_id] = text

    assert mlx_smolvlm_stage.batch_size_histogram[2] > 0
    assert "red" in outputs["img"].lower()
    assert outputs["txt"].strip()
