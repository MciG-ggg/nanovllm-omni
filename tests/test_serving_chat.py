"""The chat tab's generation limit must reach the AR sequence, not just extra."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from nanovllm_omni.backend.sampling import TorchSampler
from nanovllm_omni.engine.ar_stage import ARStage
from nanovllm_omni.models.smolvlm.stage import SmolVLMStage
from nanovllm_omni.serving.chat import _chat_sampling


class _Vlm:
    def encode(self, prompt, images):
        return torch.tensor([[1, 2, 3]]), None


def _request(max_tokens: int):
    fake = SimpleNamespace(
        vlm=_Vlm(),
        processor=SimpleNamespace(batch_decode=lambda *args, **kwargs: [""]),
        _build_merged_embeddings=lambda input_ids, pixel_values: None,
    )
    return SmolVLMStage.prepare_ar_request(fake, "hi", _chat_sampling([], max_tokens))


class _Scheduler:
    def __init__(self) -> None:
        self.sequences = []

    def add(self, sequence) -> None:
        self.sequences.append(sequence)


def test_chat_generation_limit_reaches_the_ar_sequence() -> None:
    sampling = _chat_sampling([], 256)
    assert sampling.max_tokens == 256

    request = _request(256)
    assert request.max_tokens == 256

    stage = ARStage.__new__(ARStage)
    stage._scheduler_inst = _Scheduler()
    stage._image_sequences = set()
    stage._ar_requests = {}
    stage._states = {}
    stage._request_ids = {}
    stage._sampler = TorchSampler()

    sequence = stage.enqueue_ar(request, "chat")

    assert sequence.max_tokens == 256
