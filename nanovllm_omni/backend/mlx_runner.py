"""The MLX runner: one AR step on an ``mlx_lm`` model.

A batch is dense: MLX has no variable-length attention, so every prompt
is left-padded to the longest one and ``BatchKVCache`` masks the pad
columns. This is the transitional form ADR 0015 rejects -- a short request
still pays for the longest one, and the batch runs until every member
finishes. A single sequence keeps the unpadded ``KVCache`` path.

``mlx`` is imported inside the functions, so the backend registry stays
importable on a machine without MLX.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .mlx_runner_base import MlxRunnerBase


@dataclass
class MlxConfig:
    """Per-stage config for the MLX backend.

    ``enforce_eager=False`` asks for ``mx.compile`` on the decode step;
    ``graph_max_seq_len`` is then the fixed KV capacity the graph is built
    over, since a reallocated cache changes shapes and re-traces.
    """

    model_path: str
    dtype: str = "float16"
    device: str = "gpu"
    enforce_eager: bool = True
    max_capture_bs: int = 1
    graph_max_seq_len: int = 2048
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = 64
    max_num_seqs: int = 512
    max_num_batched_tokens: int = 16384
    eos: int | None = None


class MlxFamilyAdapter:
    """Model-family hooks for the generic MLX runner.

    A model family that needs a non-``mlx_lm`` loader, processor or forward
    shape supplies a subclass; the backend still chooses the runner class
    and builds it through ``make_stage_runner``.
    """

    owns_sample_key = True
    accepts_inputs_embeds = False

    def load(self, model_path: str) -> tuple[Any, Any]:
        from ..serving.weights import load_mlx_lm

        return load_mlx_lm(model_path)

    def eos_id(self, config: MlxConfig, model: Any, tokenizer: Any) -> int | None:
        if config.eos is not None:
            return config.eos
        return min(int(token) for token in tokenizer.eos_token_ids)

    def cache_class(self) -> Any:
        from mlx_lm.models.cache import BatchKVCache

        return BatchKVCache

    def layer_count(self, model: Any) -> int:
        return len(model.layers)

    def realize(self, model: Any) -> None:
        from ..serving.weights import realize_once

        realize_once(model)

    def forward(
        self,
        model: Any,
        input_ids: Any,
        inputs_embeds: Any | None,
        cache: Any,
    ) -> Any:
        return model(input_ids, cache=cache)


class MlxStageRunner(MlxRunnerBase):
    """Runs AR steps on an ``mlx_lm`` model.

    A batch is dense: MLX has no variable-length attention, so every prompt
    is left-padded to the longest one and ``BatchKVCache`` masks the pad
    columns. This is the transitional form ADR 0015 rejects -- a short
    request still pays for the longest one, and the batch runs until every
    member finishes. A single sequence keeps the unpadded ``KVCache`` path.
    """

    def __init__(
        self,
        model_class: type,
        config: MlxConfig,
        family: MlxFamilyAdapter | None = None,
    ) -> None:
        import mlx.core as mx

        self._mx = mx
        mx.set_default_device(getattr(mx, config.device))
        self._family = family or MlxFamilyAdapter()

        # ``model_class`` is the torch factory contract; MLX picks the
        # architecture from ``config.json`` in the model directory.
        # Parameters stay mapped until the first forward (ADR 0029).
        self._model, self.tokenizer = self._family.load(config.model_path)
        eos = self._family.eos_id(config, self._model, self.tokenizer)
        if eos is not None:
            config.eos = eos
        self._model.set_dtype(getattr(mx, config.dtype))
        super().__init__(self._model, config)
        self._rng: Any = None
        self._owns_sample_key = self._family.owns_sample_key

    def _batch_cache_cls(self) -> Any:
        return self._family.cache_class()

    def _cache_layer_count(self) -> int:
        return self._family.layer_count(self._model)

    # -- execution ---------------------------------------------------------

    def forward(
        self,
        input_ids: Any,
        positions: Any,
        is_prefill: bool,
        inputs_embeds: Any | None = None,
    ) -> Any:
        """Run the model for one step; returns the last-position logits."""
        self._family.realize(self._model)
        if inputs_embeds is not None and not self._family.accepts_inputs_embeds:
            raise NotImplementedError("the MLX backend has no inputs_embeds path")
        if is_prefill:
            num_rows = input_ids.shape[0]
            if num_rows != len(self._left_padding):
                raise ValueError(
                    f"input_ids has {num_rows} rows, but left_padding has "
                    f"length {len(self._left_padding)}"
                )
            new_cache = self._new_batch_cache()
            logits = self._family.forward(self._model, input_ids, inputs_embeds, new_cache)
            self._adopt_prefill_cache(new_cache)
            return logits[:, -1, :]
        if self._cache is None:
            # A decode step without a prefill would feed one token into an
            # empty cache and return plausible-looking garbage.
            raise RuntimeError("the MLX backend needs a prefill before its first decode step")
        # MLX's cache carries the RoPE offset, so ``positions`` is not consumed.
        logits = self._family.forward(self._model, input_ids, inputs_embeds, self._cache)
        return logits[:, -1, :]

    def forward_full_sequence(self, token_ids: list[int]) -> None:
        """Run one unpadded full sequence against a fresh cache.

        The running decode cache in ``self._cache`` is untouched. Families
        that need the intermediate hidden states can wrap a model layer.
        """
        if not token_ids:
            return
        cache = self._new_batch_cache([0])
        ids = self._mx.array([list(token_ids)], dtype=self._mx.int32)
        self._family.forward(self._model, ids, None, cache)


@dataclass
class MlxGeneration:
    """One MLX decode: the token ids plus the two wall-clock phases."""

    token_ids: list[int]
    ttft_s: float
    decode_s: float


@dataclass
class MlxBatchGeneration:
    """A static dense batch: one token list per sequence plus the timings."""

    token_ids: list[list[int]]
    ttft_s: float
    decode_s: float
    steps: int


def _sequence(prompt_token_ids: list[int], sampling: Any) -> Any:
    """Build the fork ``Sequence`` that ``prepare_*`` reads."""
    from nanovllm.engine.sequence import Sequence
    from nanovllm.sampling_params import SamplingParams as ForkSamplingParams

    # The clamp mirrors ``ThinkerStage._prepare_decode`` so both tracks feed
    # the sampler the same temperature.
    temperature = float(sampling.temperature)
    if temperature <= 1e-10:
        temperature = 1e-5
    return Sequence(
        prompt_token_ids,
        ForkSamplingParams(
            temperature=temperature,
            max_tokens=sampling.max_tokens,
            ignore_eos=True,
        ),
    )


def _make_sampler(mx: Any, sequences: list[Any], samplings: list[Any], keys: list[Any]) -> Any:
    """One sampler for one or many sequences, matching the CUDA recipe.

    ``top_k`` is unused on purpose: the vendor text path does not apply it
    (only the audio codebooks do), and ADR 0021 aligns against that path.
    Each row owns its key, so a sequence's draw does not depend on how many
    others share its batch.
    """

    def sampler(logits: Any, temperatures: Any) -> Any:
        from nanovllm_omni.backend.sampling import filter_logits_mlx

        tokens = []
        for index, (sequence, sampling) in enumerate(zip(sequences, samplings, strict=True)):
            scaled = filter_logits_mlx(
                logits[index],
                sequence.token_ids,
                temperature=float(temperatures[index]),
                repetition_penalty=float((sampling.extra or {}).get("repetition_penalty", 1.05)),
                top_p=float(sampling.top_p),
            )
            keys[index], step_key = mx.random.split(keys[index])
            tokens.append(mx.random.categorical(scaled[None, :], axis=-1, key=step_key))
        return mx.concatenate(tokens, axis=0)

    return sampler


def _seed_key(mx: Any, sampling: Any) -> Any:
    seed = int(sampling.seed) if sampling.seed is not None else time.time_ns() % (2**31)
    return mx.random.key(seed)


def generate_mlx(
    runner: MlxStageRunner,
    prompt_token_ids: list[int],
    sampling: Any,
    eos_id: int | None = None,
) -> MlxGeneration:
    """Prefill then decode one sequence with the CUDA thinker's sampling recipe."""
    import mlx.core as mx

    sequence = _sequence(prompt_token_ids, sampling)
    sampler = _make_sampler(mx, [sequence], [sampling], [_seed_key(mx, sampling)])

    runner.set_context(is_prefill=True)
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill([sequence])
    temperatures = runner.prepare_sample([sequence])
    logits = runner.forward(input_ids, positions, True)
    token = int(runner.sample(logits, temperatures, sampler=sampler)[0].item())
    ttft_s = time.perf_counter() - started
    sequence.append_token(token)
    generated = [token]

    decode_started = time.perf_counter()
    while len(generated) < sampling.max_tokens and (eos_id is None or generated[-1] != eos_id):
        runner.set_context(is_prefill=False)
        input_ids, positions = runner.prepare_decode([sequence])
        temperatures = runner.prepare_sample([sequence])
        logits = runner.forward(input_ids, positions, False)
        token = int(runner.sample(logits, temperatures, sampler=sampler)[0].item())
        sequence.append_token(token)
        generated.append(token)
    decode_s = time.perf_counter() - decode_started
    runner.reset_context()
    return MlxGeneration(token_ids=generated, ttft_s=ttft_s, decode_s=decode_s)


def generate_mlx_batch(
    runner: MlxStageRunner,
    prompt_token_ids_list: list[list[int]],
    samplings: list[Any],
    eos_ids: list[int | None] | None = None,
) -> MlxBatchGeneration:
    """Prefill then decode a static dense batch, each row to its own stop."""
    import mlx.core as mx

    if len(prompt_token_ids_list) != len(samplings):
        raise ValueError("one sampling config per prompt is required")
    if eos_ids is None:
        eos_ids = [None] * len(prompt_token_ids_list)
    sequences = [
        _sequence(prompt, sampling)
        for prompt, sampling in zip(prompt_token_ids_list, samplings, strict=True)
    ]
    sampler = _make_sampler(
        mx, sequences, samplings, [_seed_key(mx, sampling) for sampling in samplings]
    )

    runner.set_context(is_prefill=True)
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill(sequences)
    temperatures = runner.prepare_sample(sequences)
    logits = runner.forward(input_ids, positions, True)
    first = runner.sample(logits, temperatures, sampler=sampler).tolist()
    ttft_s = time.perf_counter() - started
    generated = [[token] for token in first]
    finished = [eos is not None and token == eos for token, eos in zip(first, eos_ids, strict=True)]
    # The first decode step reads ``last_token``; without this the prompt's
    # last token would be fed twice and every later token would shift by one.
    for sequence, token in zip(sequences, first, strict=True):
        sequence.append_token(token)

    steps = 1
    decode_started = time.perf_counter()
    while True:
        active = {
            index
            for index in range(len(sequences))
            if not finished[index] and len(generated[index]) < samplings[index].max_tokens
        }
        if not active:
            break
        # A finished row keeps feeding its last token so the dense batch
        # stays rectangular; its cache grows but nothing reads that row.
        input_ids, positions = runner.prepare_decode(sequences)
        temperatures = runner.prepare_sample(sequences)
        logits = runner.forward(input_ids, positions, False)
        tokens = runner.sample(logits, temperatures, sampler=sampler).tolist()
        steps += 1
        for index, token in enumerate(tokens):
            if index not in active:
                continue
            sequences[index].append_token(token)
            generated[index].append(token)
            if eos_ids[index] is not None and token == eos_ids[index]:
                finished[index] = True
    decode_s = time.perf_counter() - decode_started
    runner.reset_context()
    return MlxBatchGeneration(token_ids=generated, ttft_s=ttft_s, decode_s=decode_s, steps=steps)
