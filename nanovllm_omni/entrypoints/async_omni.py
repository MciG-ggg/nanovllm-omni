"""AsyncOmni: async-iterator aligned entry point.

Returns an ``AsyncIterator[OmniRequestOutput]`` that submits the prompt
batch to the executor's single engine loop and yields each request as it
completes. The underlying ``PipelineRunner`` stays single-threaded; the
executor bridges completions to the asyncio event loop with futures.

``AsyncOmni`` shares ``OmniBase`` with ``Omni`` but does not subclass
``Omni``: the reference keeps them as siblings because their ``generate``
signatures differ (per-request ``sampling_params`` here, per-prompt
``sampling_params_list`` there). Inheriting one from the other would make
one of the two signatures a lie about substitutability.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable

from ..config.params import (
    ModalPayload,
    OmniPromptType,
    SamplingParams,
    normalize_modal_inputs,
)
from ..outputs import OmniRequestOutput
from .base import OmniBase
from .omni import _as_list, _make_output, _split_prompt


class AsyncOmni(OmniBase):
    async def generate(
        self,
        prompts: OmniPromptType | Iterable[OmniPromptType],
        sampling_params: SamplingParams | None = None,
        use_tqdm: bool = True,
        *,
        sampling_params_list: SamplingParams | list[SamplingParams] | None = None,
    ) -> AsyncIterator[OmniRequestOutput]:
        if sampling_params is not None and sampling_params_list is not None:
            raise ValueError("pass sampling_params or sampling_params_list, not both")
        prompts_list = _as_list(prompts)
        if sampling_params_list is None:
            per_prompt = [sampling_params] * len(prompts_list)
        elif isinstance(sampling_params_list, SamplingParams):
            per_prompt = [sampling_params_list] * len(prompts_list)
        else:
            per_prompt = list(sampling_params_list)
        executor = self._ensure_executor()
        final_output_type = self._final_output_type()
        prepared = [_split_prompt(prompt) for prompt in prompts_list]
        texts: list[str] = []
        samplings: list[SamplingParams | None] = []
        modals: list[ModalPayload | None] = []
        for idx, (text, modal) in enumerate(prepared):
            sp = per_prompt[idx] if idx < len(per_prompt) else None
            modal, sp = normalize_modal_inputs(modal, sp)
            texts.append(text)
            samplings.append(sp)
            modals.append(modal)
        async for payload, stage_ms in executor.stream_many(
            texts,
            samplings,
            modals,
        ):
            yield _make_output(payload, stage_ms, final_output_type)


__all__ = ["AsyncOmni"]
