"""DiffusionRunner: owns one DiffusionPipeline and drives the denoise loop.

Entry points:
- ``run_sync(payload, sampling)`` — full loop, returns [DiffusionOutput]
- ``run(payload, sampling)`` — run_sync + first image/action, for PipelineRunner

The runner drives ``self.pipeline`` directly; it keeps no duplicate 1:1
forwarding methods with the same signatures.

``num_steps`` has one source: ``state.metadata["num_steps"]``, written by
``prepare_encode``. There is no payload / sampling fallback — a pipeline
that forgets it fails loudly instead of silently running one step.

See ``docs/dev/nanovllm-omni-diffusion-mirror.md`` §2.3.
"""

from __future__ import annotations

from typing import Any

from nanovllm_omni.engine.stage_engine import StageEngine

from .interface import DiffusionOutput, DiffusionPipeline, StepState


def _resolve_num_steps(state: StepState) -> int:
    """The one place the denoise loop length is read."""
    return int(state.metadata["num_steps"])


class DiffusionRunner(StageEngine):
    """Drives one DiffusionPipeline through the denoise loop."""

    def __init__(self, pipeline: DiffusionPipeline) -> None:
        super().__init__()
        self.pipeline = pipeline

    def run(self, payload: Any, sampling: Any = None) -> Any:
        """Run to completion; return the first image/action (or None).

        The shape PipelineRunner needs. Synchronous single-process call —
        no thread pool (the old InlineDiffusionClient built one and never
        used it).
        """
        outputs = self.run_sync(payload, sampling)
        if outputs and outputs[0].actions:
            return outputs[0].actions[0]
        if outputs and outputs[0].images:
            return outputs[0].images[0]
        return None

    def __call__(self, payload: Any, sampling: Any = None) -> Any:
        """PipelineRunner dispatch entry: ``instance(payload, sampling)``.

        DIFFUSION factories return a ``DiffusionRunner`` directly so
        ``PipelineRunner.run`` has one dispatch path for every stage.
        """
        return self.run(payload, sampling)

    def run_sync(self, payload: Any, sampling: Any = None) -> list[DiffusionOutput]:
        """Run the full denoise loop synchronously. Returns [DiffusionOutput]."""
        state = self.pipeline.prepare_encode(payload, sampling)
        num_steps = _resolve_num_steps(state)
        for step in range(num_steps):
            noise_pred = self.pipeline.denoise_step(state, step=step, num_steps=num_steps)
            self.pipeline.step_scheduler(state, noise_pred)
        return [self.pipeline.post_decode(state)]


__all__ = ["DiffusionRunner"]
