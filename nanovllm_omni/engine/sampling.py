"""Shared text-token logit filter: temperature, repetition penalty, then top-p."""

from __future__ import annotations

from typing import Any

import numpy as np


def apply_repetition_penalty(
    logits: np.ndarray, token_ids: list[int], penalty: float
) -> np.ndarray:
    """Divide each already-seen token's logit by ``penalty`` exactly once."""
    penalised = np.array(logits, dtype=np.float32, copy=True)
    if token_ids:
        seen = np.array(list(set(token_ids)), dtype=np.int64)
        penalised[seen] /= np.float32(penalty)
    return penalised


def apply_top_p(logits: np.ndarray, top_p: float) -> np.ndarray:
    """Drop nucleus tail logits to -inf; the highest token is always kept."""
    filtered = np.array(logits, dtype=np.float32, copy=True)
    if not top_p < 1.0:
        return filtered
    order = np.argsort(-filtered, kind="stable")
    ordered = filtered[order]
    shifted = ordered - ordered.max()
    exp = np.exp(shifted)
    cumulative = np.cumsum(exp / exp.sum())
    # Shift right by one so a token is removed only after the mass ahead of it
    # already exceeds top_p. Index 0 stays; that is the vendor recipe.
    removed = np.concatenate((np.array([False]), cumulative[:-1] > np.float32(top_p)))
    filtered[order[removed]] = -np.inf
    return filtered


def filter_logits(
    logits: np.ndarray,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
) -> np.ndarray:
    """Return float32 logits after temperature, repetition penalty, and top-p."""
    scaled = np.array(logits, dtype=np.float32, copy=True)
    scaled /= np.float32(temperature) + np.float32(1e-9)
    scaled = apply_repetition_penalty(scaled, token_ids, repetition_penalty)
    if top_p < 1.0:
        scaled = apply_top_p(scaled, top_p)
    return scaled


def filter_logits_torch(
    logits_row: Any,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
) -> Any:
    """Filter one torch logit row and return it on that row's device."""
    import torch

    values = logits_row.detach().to(dtype=torch.float32).cpu().numpy()
    filtered = filter_logits(
        values,
        token_ids,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        top_p=top_p,
    )
    return torch.from_numpy(filtered).to(device=logits_row.device)


def filter_logits_mlx(
    logits_row: Any,
    token_ids: list[int],
    *,
    temperature: float,
    repetition_penalty: float,
    top_p: float,
) -> Any:
    """Filter one MLX logit row and return a float32 ``mx.array``."""
    import mlx.core as mx

    values = np.array(logits_row.astype(mx.float32))
    filtered = filter_logits(
        values,
        token_ids,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        top_p=top_p,
    )
    return mx.array(filtered)
