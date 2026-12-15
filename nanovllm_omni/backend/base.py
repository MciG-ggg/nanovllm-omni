"""Backend seam: one AR execution path per array framework.

The scheduler layer is already framework-free. ``engine/stage_engine.py``
and ``engine/runner.py`` import no torch at all, and so do the fork's
``engine/scheduler.py`` / ``engine/sequence.py`` / ``engine/block_manager.py``
-- batch formation, slot reuse, preemption and chunked prefill all live
in plain Python.

What is *not* framework-free is the physical step: ``prepare_*`` builds
the batch tensors, ``forward`` runs the model, ``sample`` draws a token.
Those three are CUDA-only today, because the fork's attention kernel is.

This package names that seam. A backend supplies the device, the dtype,
whether its KV cache is dense or paged, and a ``StageRunner`` that runs
one step.

See ``docs/adr/0013-backend-abstraction.md`` for why the seam is drawn
here and not one level up.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class StageRunner(Protocol):
    """One AR step, framework-free.

    The sequence objects handed in and out are the fork's ``Sequence``:
    plain Python, shared by every backend. Only the values crossing this
    boundary are framework-specific -- batch tensors on the way in,
    logits and token ids on the way out.
    """

    config: Any
    """The backend's per-stage config object.

    Stages write their graph-choice knobs onto it before the runner is
    built, so it has to be a mutable object on every backend.
    """

    def set_context(self, is_prefill: bool, **kwargs: Any) -> None:
        """Install whatever per-step state the backend's attention reads.

        The fork keeps this in module-level globals; MLX keeps it in the
        cache object. Either way the stage does not know which.
        """

    def reset_context(self) -> None:
        """Clear the per-step state installed by ``set_context``."""

    def prepare_prefill(self, seqs: list[Any]) -> tuple[Any, Any]:
        """Build the batch tensors for a prefill step."""

    def prepare_decode(self, seqs: list[Any]) -> tuple[Any, Any]:
        """Build the batch tensors for a decode step."""

    def prepare_step(self, seqs: list[Any]) -> tuple[Any, Any, bool]:
        """Build one step for a possibly mixed batch.

        Returns ``(input_ids, positions, is_prefill)``.
        """

    def select_sample_logits(self, seqs: list[Any], logits: Any) -> Any:
        """One logits row per request from a mixed or dense step."""

    def filter_cache_rows(self, batch_indices: list[int]) -> None:
        """Drop dense cache rows for sequences no longer running."""

    def prepare_sample(self, seqs: list[Any]) -> Any:
        """Build the per-sequence sampling parameters (temperatures)."""

    def forward(
        self,
        input_ids: Any,
        positions: Any,
        is_prefill: bool,
        inputs_embeds: Any | None = None,
    ) -> Any:
        """Run the model for one step; returns logits."""

    def sample(
        self,
        logits: Any,
        temperatures: Any,
        sampler: Any = None,
    ) -> Any:
        """Draw one token per sequence.

        ``sampler`` overrides the backend's own sampler when given. It is
        called as ``sampler(logits, temperatures)`` and must return a
        flat token-id batch. Families that need a vendor sampling recipe
        (repetition penalty, staggered codebooks) pass one instead of
        reaching into the runner.
        """

    @property
    def model(self) -> Any:
        """The model object behind this runner.

        Families that run a non-AR path over the same weights reach for
        it directly -- SmolVLM's vision tower and connector.
        """


@runtime_checkable
class Backend(Protocol):
    """A device plus the way AR steps run on it."""

    name: str
    device: str
    dtype: str

    def make_config(self, model_path: str, **kwargs: Any) -> Any:
        """Build the backend's per-stage config object.

        The torch backend returns the fork's ``Config``; the MLX backend
        returns its own. Stage code asks the backend instead of importing
        a framework's config class.
        """

    def prepare_stage(self, config: Any) -> None:
        """Initialize backend runtime state before the runner is built.

        The torch tracks initialize the process group here; NPU/Ascend also
        force eager and disable dynamo. The MLX track has nothing to do.
        """

    def make_stage_runner(
        self, model_class: type, config: Any, *, family: Any = None
    ) -> StageRunner:
        """Build the runner that executes AR steps for one stage."""

    def make_ar_execution(self, runner: StageRunner) -> Any:
        """Build the one-step executor matching this backend's KV layout.

        The stage hands this object to ``ARStage`` so the stage never
        branches on a backend name or probes the runner's attributes.
        """

    def prepare_model_class(self, model_class: type, *, vision: bool = False) -> type:
        """Bind backend-specific model-class options.

        Ascend's plain-transformers vision tower asks for eager attention;
        torch and MLX return the class unchanged.
        """

    def make_decode_helper(self, runner: StageRunner, family: Any) -> Any:
        """Optional family decode helper (MiniMind's ``MlxDecode``); else None."""

    def make_family_runner(
        self,
        *,
        torch_factory: Any,
        mlx_factory: Any,
        **kwargs: Any,
    ) -> Any:
        """Choose a family-provided runner for this backend's hardware."""

    def make_family_support(self, *, torch_factory: Any, mlx_factory: Any) -> Any:
        """Choose a family-provided support object for this backend's hardware."""

    def checkpoint_for_role(self, checkpoint: str, role: str) -> str:
        """Map a family checkpoint to this backend's on-disk layout."""


__all__ = ["Backend", "StageRunner"]
