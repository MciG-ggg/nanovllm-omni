"""Pipeline and deploy configuration registry.

The data-driven pipeline abstraction (PipelineConfig + StageConfig) and the
deploy / runtime split (DeployConfig + DeployStageConfig) live here. This
module is the registry-of-record: it exposes ``OMNI_MODELS``,
``OmniModelRegistry``, ``OMNI_PIPELINES``, ``register_pipeline``,
``resolve_pipeline_config``, ``load_deploy_config``, ``merge_pipeline_deploy``,
``StageExecutionType``, and ``resolve_stage_factory``.

Design basis: 10-round grill session. Field set and alignment boundary
are enforced by the registry contract tests.

The registry keeps model classes and stage wrappers separate. Model classes
use lazy HF-architecture registrations; stage factories and processors use
``(module_name, attribute_name)`` tuples resolved via ``resolve_stage_factory``.
``kind`` is the :class:`StageExecutionType` enum
mirroring the reference's LLM_AR / LLM_GENERATION / DIFFUSION / CODEC taxonomy.
Per-stage modules are no longer statically imported by ``pipeline.py``; the
pipeline topology file is now fully declarative.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

type ModelRegistration = tuple[str, str, str]
type StageFactoryRegistration = tuple[str, str]


@dataclass(frozen=True)
class LazyRegisteredModel:
    """Import a registered model class only when a caller resolves it."""

    module_name: str
    class_name: str

    def resolve(self) -> type[Any]:
        module = importlib.import_module(self.module_name)
        return getattr(module, self.class_name)


class ModelRegistry:
    """Architecture-to-model registry with lazy module imports."""

    def __init__(self, registrations: Mapping[str, ModelRegistration] | None = None) -> None:
        self._registrations = dict(registrations or {})

    def register(self, architecture: str, registration: ModelRegistration) -> None:
        if architecture in self._registrations:
            raise ValueError(f"model architecture {architecture!r} is already registered")
        self._registrations[architecture] = registration

    def resolve(self, architecture: str) -> type[Any]:
        try:
            folder, module, class_name = self._registrations[architecture]
        except KeyError as exc:
            raise KeyError(f"unknown model architecture {architecture!r}") from exc
        return LazyRegisteredModel(
            module_name=f"nanovllm_omni.models.{folder}.{module}",
            class_name=class_name,
        ).resolve()

    def registrations(self) -> Mapping[str, ModelRegistration]:
        return self._registrations.copy()


OMNI_MODELS: dict[str, ModelRegistration] = {
    "MiniMindThinker": ("minimind_omni", "thinker", "MiniMindThinker"),
    "SmolVLMForConditionalGeneration": (
        "smolvlm",
        "smolvlm",
        "SmolVLMForConditionalGeneration",
    ),
}

OmniModelRegistry = ModelRegistry(OMNI_MODELS)


class StageExecutionType(StrEnum):
    """Pipeline-stage execution taxonomy.

    Mirrors the reference's StageExecutionType (LLM_AR / LLM_GENERATION /
    DIFFUSION / CODEC). ``StrEnum`` so members compare equal to legacy
    string values (``StageExecutionType.LLM_AR == "ar"``) while remaining
    a closed set. Add new members here when a new execution class is
    introduced; callers compare against the member, not the value.
    """

    LLM_AR = "ar"
    LLM_GENERATION = "generation"
    DIFFUSION = "diffusion"
    CODEC = "codec"


def resolve_stage_factory(registration: StageFactoryRegistration) -> Callable[..., Any]:
    """Resolve a ``(module_name, attribute_name)`` reference lazily."""
    if (
        not isinstance(registration, tuple)
        or len(registration) != 2
        or not all(isinstance(value, str) and value for value in registration)
    ):
        raise ValueError(
            "stage registration must be a (module_name, attribute_name) tuple, "
            f"got {registration!r}"
        )
    module_name, attr = registration
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(f"stage registration {registration!r}: cannot import module") from e
    try:
        return getattr(module, attr)
    except AttributeError as e:
        raise AttributeError(
            f"stage registration {registration!r}: module has no attribute {attr!r}"
        ) from e


@dataclass(frozen=True)
class StageConfig:
    """Frozen description of a single pipeline stage.

    ``kind`` is a :class:`StageExecutionType` member. ``stage_factory`` and
    ``process_input`` are ``(module_name, attribute_name)`` tuples that
    :func:`resolve_stage_factory` turns into live callables.
    ``process_input`` is the bridge hook that converts the previous
    stage's output into this stage's input; ``None`` means the engine
    passes the previous output through unchanged.
    """

    stage_id: int
    name: str
    kind: StageExecutionType
    stage_factory: StageFactoryRegistration
    model_architecture: str | None = None
    process_input: StageFactoryRegistration | None = None
    input_sources: tuple[int, ...] = ()
    is_terminal: bool = False
    final_output_type: str | None = None
    diffusers_class_name: str | None = None

    def __post_init__(self) -> None:
        # Validate the declaration shape at registration time, but keep
        # imports lazy so CPU-only hosts can inspect topology safely.
        if not isinstance(self.kind, StageExecutionType):
            raise TypeError(
                f"StageConfig.kind must be a StageExecutionType member, "
                f"got {type(self.kind).__name__}: {self.kind!r}"
            )
        for field_name, registration in (
            ("stage_factory", self.stage_factory),
            ("process_input", self.process_input),
        ):
            if registration is None:
                continue
            if (
                not isinstance(registration, tuple)
                or len(registration) != 2
                or not all(isinstance(value, str) and value for value in registration)
            ):
                raise TypeError(
                    f"StageConfig.{field_name} must be a "
                    f"(module_name, attribute_name) tuple, got {registration!r}"
                )


@dataclass(frozen=True)
class PipelineConfig:
    """Frozen description of a pipeline (a model family)."""

    name: str
    stages: tuple[StageConfig, ...]
    default_deploy_config_name: str
    registration_handles: tuple[str, ...] = ()
    # HF architecture aliases: disambiguates siblings that ship the same
    # ``model_type`` (e.g. SmolVLA + a hypothetical next-gen variant). When
    # ``try_infer_model_type`` finds multiple candidates by ``model_type`` or
    # path basename, it intersects ``hf_config.architectures`` against this
    # tuple and returns the first pipeline with a non-empty intersection
    # whose ``hf_config_predicate`` (if any) accepts the loaded config.
    hf_architectures: tuple[str, ...] = ()
    hf_config_predicate: Callable[[Any], bool] | None = None
    # The full three-stage pipeline is the only supported runtime mode; the
    # legacy collapsed (single-thinker end-to-end) path was retired after
    # RTX-3050 real-weight validation.
    supported_pipeline_kinds: tuple[str, ...] = ("full",)


@dataclass(frozen=True)
class DeployStageConfig:
    """Per-stage runtime / sampling defaults loaded from a deploy YAML."""

    name: str
    default_sampling_params: dict[str, Any] = field(default_factory=dict)
    max_num_batched_tokens: int | None = None
    max_num_seqs: int | None = None
    gpu_memory_utilization: float | None = None
    device: str | None = None
    devices: str | tuple[str, ...] | None = None
    backend: str | None = None
    ar_prefill_admission_min_batch: int | None = None
    ar_prefill_admission_max_wait_ms: float | None = None
    ar_prefill_admission_min_running: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.default_sampling_params, dict):
            raise ValueError("default_sampling_params must be a mapping")
        _validate_optional_runtime_int("max_num_batched_tokens", self.max_num_batched_tokens)
        _validate_optional_runtime_int("max_num_seqs", self.max_num_seqs)
        for field_name in (
            "ar_prefill_admission_min_batch",
            "ar_prefill_admission_min_running",
        ):
            value = getattr(self, field_name)
            if value is not None:
                _validate_runtime_int(field_name, value, minimum=0)
        if self.ar_prefill_admission_max_wait_ms is not None and (
            isinstance(self.ar_prefill_admission_max_wait_ms, bool)
            or not isinstance(self.ar_prefill_admission_max_wait_ms, (int, float))
            or self.ar_prefill_admission_max_wait_ms < 0
        ):
            raise ValueError(
                "ar_prefill_admission_max_wait_ms must be >= 0, "
                f"got {self.ar_prefill_admission_max_wait_ms!r}"
            )
        if (
            self.ar_prefill_admission_min_batch is not None
            and self.ar_prefill_admission_min_batch > 1
            and (
                self.ar_prefill_admission_max_wait_ms is None
                or self.ar_prefill_admission_max_wait_ms <= 0
            )
        ):
            raise ValueError(
                "ar_prefill_admission_min_batch > 1 needs " "ar_prefill_admission_max_wait_ms > 0"
            )
        if self.gpu_memory_utilization is not None and not (
            isinstance(self.gpu_memory_utilization, (int, float))
            and not isinstance(self.gpu_memory_utilization, bool)
            and 0 < self.gpu_memory_utilization <= 1
        ):
            raise ValueError(
                "gpu_memory_utilization must be a number in (0, 1], "
                f"got {self.gpu_memory_utilization!r}"
            )
        if self.device is not None and not isinstance(self.device, str):
            raise ValueError(f"device must be a string or null, got {self.device!r}")
        if self.backend is not None and not isinstance(self.backend, str):
            raise ValueError(f"backend must be a string or null, got {self.backend!r}")
        if self.backend is not None:
            from nanovllm_omni.backend import validate_backend_name

            validate_backend_name(self.backend)
        if self.devices is not None and not isinstance(self.devices, (str, tuple)):
            raise ValueError(f"devices must be a string, sequence, or null, got {self.devices!r}")
        if isinstance(self.devices, tuple) and not all(
            isinstance(device, str) for device in self.devices
        ):
            raise ValueError(f"devices must contain only strings, got {self.devices!r}")


@dataclass(frozen=True)
class DeployConfig:
    """Runtime knob bundle loaded from one deploy YAML.

    ``stages`` carries per-stage sampling defaults and resource knobs.
    Only knobs that a stage actually reads belong here: a key that is
    parsed but never consumed makes the YAML lie about what it controls.
    """

    stages: tuple[DeployStageConfig, ...] = ()


def _validate_runtime_int(name: str, value: Any, minimum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def _validate_optional_runtime_int(name: str, value: Any, *, minimum: int = 1) -> None:
    if value is not None:
        _validate_runtime_int(name, value, minimum=minimum)


def _parse_optional_int(data: Mapping[str, Any], key: str, *, minimum: int = 1) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer, got {value!r}") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{key} must be an integer, got {value!r}")
    _validate_optional_runtime_int(key, parsed, minimum=minimum)
    return parsed


def _parse_optional_float(data: Mapping[str, Any], key: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number, got {value!r}") from exc


def _parse_optional_bool(data: Mapping[str, Any], key: str) -> bool | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{key} must be a boolean, got {value!r}")


def _parse_devices(data: Mapping[str, Any]) -> str | tuple[str, ...] | None:
    value = data.get("devices")
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(device, str) for device in value):
        return tuple(value)
    raise ValueError(f"devices must be a string, sequence of strings, or null, got {value!r}")


OMNI_PIPELINES: dict[str, PipelineConfig | Callable[[Any], PipelineConfig | None]] = {}


PipelineResolver = Callable[[Any], PipelineConfig | None]


def _resolve_value(
    value: PipelineConfig | PipelineResolver | None, hf_config: Any | None
) -> PipelineConfig | None:
    """Resolve a registry entry. Callables are invoked with ``hf_config``."""
    if value is None:
        return None
    return value(hf_config) if callable(value) else value


def _register_pipeline_key(key: str, value: PipelineConfig | PipelineResolver) -> None:
    existing = OMNI_PIPELINES.get(key)
    if existing is value:
        return
    if existing is not None:
        raise ValueError(f"pipeline key {key!r} is already registered")
    OMNI_PIPELINES[key] = value


def register_pipeline(
    pipeline: PipelineConfig | PipelineResolver,
    model_type: str | None = None,
    *,
    registration_handles: tuple[str, ...] | None = None,
) -> None:
    """Register a PipelineConfig (or resolver) under a model_type key.

    Mirrors the reference's ``register_pipeline``: a ``PipelineConfig`` registers
    under ``pipeline.name`` plus its ``registration_handles``; a callable
    resolver needs an explicit ``model_type`` (it can resolve to different
    pipelines depending on ``hf_config``).

    Duplicate keys raise ``ValueError``. The one exception is registering
    the same declaration object under its own name and an identical alias;
    that is one declaration with two lookup keys, not a collision.
    """
    if callable(pipeline):
        if model_type is None:
            raise ValueError("model_type must be provided when registering a pipeline resolver")
        _register_pipeline_key(model_type, pipeline)
        if registration_handles:
            for handle in registration_handles:
                _register_pipeline_key(handle, pipeline)
        return
    if not isinstance(pipeline, PipelineConfig):
        raise TypeError(
            f"register_pipeline expected PipelineConfig or callable, "
            f"got {type(pipeline).__name__}"
        )
    _register_pipeline_key(pipeline.name, pipeline)
    for handle in pipeline.registration_handles:
        _register_pipeline_key(handle, pipeline)


def resolve_pipeline_config(model_type: str, hf_config: Any | None = None) -> PipelineConfig | None:
    """Look up a registered pipeline by model type or alias handle.

    ``OMNI_PIPELINES`` may hold either a ``PipelineConfig`` (returned as-is)
    or a callable resolver ``(hf_config) -> PipelineConfig | None`` (invoked
    with ``hf_config``). This mirrors the reference's pipeline registry; the
    first parameter is named ``model_type`` to match the reference's
    ``resolve_pipeline_config`` keyword signature for keyword callers.
    """
    return _resolve_value(OMNI_PIPELINES.get(model_type), hf_config)


def load_deploy_config(path: str | Path) -> DeployConfig:
    """Parse a deploy YAML into a DeployConfig.

    Unknown keys are ignored so older configs keep loading.
    """
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, Mapping):
        raise ValueError("deploy YAML must contain a mapping at the top level")
    return DeployConfig(
        stages=tuple(
            DeployStageConfig(
                name=str(s.get("name", "")),
                default_sampling_params=dict(s.get("default_sampling_params", {}) or {}),
                max_num_batched_tokens=_parse_optional_int(s, "max_num_batched_tokens"),
                max_num_seqs=_parse_optional_int(s, "max_num_seqs"),
                gpu_memory_utilization=_parse_optional_float(s, "gpu_memory_utilization"),
                device=s.get("device"),
                devices=_parse_devices(s),
                backend=s.get("backend"),
                ar_prefill_admission_min_batch=_parse_optional_int(
                    s, "ar_prefill_admission_min_batch", minimum=0
                ),
                ar_prefill_admission_max_wait_ms=_parse_optional_float(
                    s, "ar_prefill_admission_max_wait_ms"
                ),
                ar_prefill_admission_min_running=_parse_optional_int(
                    s, "ar_prefill_admission_min_running", minimum=0
                ),
            )
            for s in data.get("stages", [])
        ),
    )


def merge_pipeline_deploy(
    pipeline_cfg: PipelineConfig,
    deploy_cfg: DeployConfig,
) -> tuple[tuple[StageConfig, dict[str, Any]], ...]:
    """Combine a PipelineConfig with a DeployConfig into per-stage (config, defaults).

    The merge is name-based: each StageConfig's ``name`` is matched against
    DeployStageConfig entries. Stages with no deploy entry receive an empty
    sampling-params dict. Returns a tuple aligned with ``pipeline_cfg.stages``,
    in stage order.
    """
    defaults_by_name = {s.name: s.default_sampling_params for s in deploy_cfg.stages}
    return tuple(
        (stage, dict(defaults_by_name.get(stage.name, {}))) for stage in pipeline_cfg.stages
    )


def _load_builtin_pipelines() -> None:
    """Import model-family pipeline modules for side-effect registration.

    Kept at module bottom so ``register_pipeline`` is already defined when
    the imported modules call it. New families add one import here.
    """
    from nanovllm_omni.models.minimind_omni import pipeline as _minimind_pipeline  # noqa: F401
    from nanovllm_omni.models.sd_turbo import pipeline as _sd_turbo_pipeline  # noqa: F401
    from nanovllm_omni.models.smolvla import pipeline as _smolvla_pipeline  # noqa: F401
    from nanovllm_omni.models.smolvlm import pipeline as _smolvlm_pipeline  # noqa: F401


_load_builtin_pipelines()
