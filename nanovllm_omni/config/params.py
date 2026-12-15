import copy
import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NotRequired, TypedDict

from nanovllm_omni.backend.device import default_torch_device

# The fork's AR path rejects MPS; keep the engine default cuda -> npu -> cpu.
_default_device = partial(default_torch_device, include_mps=False)


class OmniTextPrompt(TypedDict):
    """One text prompt with optional explicit multimodal fields.

    Mirrors the reference ``OmniTextPrompt`` shape. The string prompt is
    separate from the typed :class:`ModalPayload` once it enters the engine.
    """

    prompt: str
    image: NotRequired[Any]
    images: NotRequired[list[Any]]
    wrist_image: NotRequired[Any]
    state: NotRequired[Any]


type OmniPromptType = str | OmniTextPrompt | dict[str, Any]
"""One generate() prompt: text, or a dict carrying modal content."""

MODAL_KEYS = frozenset({"image", "images", "wrist_image", "state"})


@dataclass(frozen=True, eq=False)
class ModalPayload(Mapping[str, Any]):
    """Typed multimodal payload carried beside ``SamplingParams``.

    Stage inputs use this explicit channel instead of overloading
    ``SamplingParams.extra``. Equality with a mapping keeps legacy caller
    assertions readable while the engine sees one normalized object.
    """

    values: Mapping[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)

    def __bool__(self) -> bool:
        return bool(self.values)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, ModalPayload):
            return dict(self.values) == dict(other.values)
        if isinstance(other, Mapping):
            return dict(self.values) == dict(other)
        return NotImplemented

    def as_dict(self) -> dict[str, Any]:
        return dict(self.values)


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 16
    stop: list[str] | None = None
    seed: int | None = None
    n: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


def normalize_modal_inputs(
    modal: ModalPayload | Mapping[str, Any] | None,
    sampling: SamplingParams | None,
) -> tuple[ModalPayload | None, SamplingParams | None]:
    """Move legacy multimodal keys out of ``SamplingParams.extra``.

    External callers still pass ``SamplingParams(extra={"images": ...})`` or
    dict prompts; normalize both at the boundary so stages only consume the
    explicit ``ModalPayload`` channel afterwards.
    """
    explicit: dict[str, Any] = {}
    if isinstance(modal, ModalPayload):
        explicit = dict(modal.values)
    elif modal:
        explicit = dict(modal)
    extra = getattr(sampling, "extra", None) if sampling is not None else None
    if not isinstance(extra, Mapping) or not any(key in extra for key in MODAL_KEYS):
        return (ModalPayload(explicit) if explicit else None), sampling
    legacy = {key: extra[key] for key in MODAL_KEYS if key in extra and extra[key] is not None}
    merged = {**legacy, **explicit}
    remaining = {key: value for key, value in extra.items() if key not in MODAL_KEYS}
    assert sampling is not None
    if dataclasses.is_dataclass(sampling):
        normalized_sampling = dataclasses.replace(sampling, extra=remaining)
    else:
        normalized_sampling = copy.copy(sampling)
        normalized_sampling.extra = remaining
    return (ModalPayload(merged) if merged else None), normalized_sampling


@dataclass
class OmniEngineArgs:
    model: str | None = None
    # NOTE: ``enforce_eager`` is intentionally absent from this dataclass.
    # Each stage's fork ``Config`` owns its own ``enforce_eager`` flag
    # (set inside the stage code per ADR-0005), so an Omni-level knob
    # would either silently shadow or silently disagree with the
    # per-stage setting. A caller passing ``enforce_eager=...`` now
    # raises TypeError instead of being silently ignored.
    gpu_memory_utilization: float = 0.9
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    dtype: str | None = None
    tensor_parallel_size: int = 1
    # The MiniMind-O pipeline path ignores this flag: the repo registers
    # its own ``minimind-o`` config class, so the hub's ``auto_map`` file
    # never runs (see ``models/minimind_omni/hf_config.py``).
    trust_remote_code: bool = True
    # Which array framework the stages run on; ``None`` keeps each stage's
    # own default (torch). Names come from ``nanovllm_omni.backend``;
    # ``available_backends()`` lists them. An unknown name is rejected at
    # construction time by ``validate_backend`` rather than inside a stage.
    backend: str | None = None
    # Lazy default: ``_default_device()`` resolves at OmniEngineArgs() time
    # to "cuda" if torch sees a GPU, else "cpu". Keep the annotation as
    # ``str | None`` because the annotation is static and torch may not
    # be importable when this module is read.
    device: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __init__(self, model: str | None = None, **kwargs: Any):
        self.model = model
        self.extra = dict(kwargs.pop("extra", None) or {})
        # ``enforce_eager`` was intentionally removed: see the
        # dataclass-level note above. Surface the deletion loudly so a
        # caller still passing it sees TypeError instead of a
        # silently-ignored kwarg.
        if "enforce_eager" in kwargs:
            raise TypeError(
                "OmniEngineArgs no longer accepts 'enforce_eager' — "
                "each stage's fork Config owns its own flag "
                "(see ADR-0005). Drop the kwarg."
            )
        # Iterate dataclass fields instead of maintaining a parallel set:
        # adding a new typed field to the class now picks it up here automatically.
        for f in dataclasses.fields(self):
            if f.name in ("model", "extra"):
                continue
            default = f.default
            if f.name == "device" and "device" not in kwargs:
                # Lazy default: prefer CUDA when torch is available, fall
                # back to CPU. Computed at __init__ time so importing this
                # module does not require torch.
                default = _default_device()
            setattr(self, f.name, kwargs.pop(f.name, default))
        self.extra.update(kwargs)
        self.validate_backend()

    def validate_backend(self) -> None:
        """Fail fast on an unknown backend name.

        ``get_backend`` raises too, but it raises inside a stage constructor:
        by then the pipeline is half built. Checking the name here keeps the
        error at the argument boundary, where the typo is, and avoids building
        a backend just to validate its name.
        """
        from nanovllm_omni.backend import validate_backend_name

        validate_backend_name(self.backend)
        validate_backend_name(self.extra.get("backend"))
