"""Bridge capture for the MiniMind-O thinker.

``recapture_bridge_minimind`` re-runs the model over the full sequence to
get the bridge rows the talker cross-attends to. It is the CUDA track's
path; the MLX track gets its rows from the runner's own ``recapture_bridge``.
"""

from __future__ import annotations

from typing import Any


def recapture_bridge_minimind(
    stage_runner: Any,
    full_ids: list[int],
    bridge_hidden: Any,
) -> Any:
    """One full-sequence prefill to replace the paged-KV bridge.

    The decode loop forwards one token per step (paged KV cache),
    but vendor ``MiniMindOmni`` runs full-sequence attention each
    step (``use_cache=False``). The rows are not bit-equal, and the
    talker cross-attends to them — so re-run the full sequence once
    and take that bridge instead.

    The re-run uses the runner's explicit stateless full-sequence forward:
    a request can finish while others are still decoding, so the prefill
    must not write into the paged cache slots those sequences own.
    """
    if not full_ids or bridge_hidden is None:
        return bridge_hidden
    n_total = len(full_ids)
    device = bridge_hidden.device
    stage_runner.forward_full_sequence(full_ids)
    full_bridge = stage_runner.bridge_hidden()
    if full_bridge is not None:
        # The buffer holds ``max_position`` rows; only the first ``n_total``
        # carry this sequence.
        bridge_hidden = full_bridge[:n_total].detach().to(device).clone()
    return bridge_hidden


__all__ = ["recapture_bridge_minimind"]
