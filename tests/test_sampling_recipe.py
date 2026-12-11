"""Torch and MLX text filters are one recipe: same logits, same output."""

from __future__ import annotations

import numpy as np
import pytest

from nanovllm_omni.engine.sampling import filter_logits

_TOKEN_IDS = [3, 7, 7, 11, 60, 3, 0]


def _logits() -> np.ndarray:
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(64).astype(np.float32) * 5.0
    logits[3] = logits[7]
    logits[10] = logits[11] = logits[12]
    return logits


def _torch_recipe(
    logits: np.ndarray,
    token_ids: list[int],
    temperature: float,
    penalty: float,
    top_p: float,
) -> np.ndarray:
    torch = pytest.importorskip("torch")

    logits_i = torch.tensor(logits).float() / (temperature + 1e-9)
    if token_ids:
        history = torch.tensor(list(set(token_ids)), dtype=torch.long)
        logits_i[history] /= penalty
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits_i, descending=True)
        remove = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        logits_i[sorted_indices[remove]] = -float("inf")
    return logits_i.numpy()


def _mlx_recipe(
    logits: np.ndarray,
    token_ids: list[int],
    temperature: float,
    penalty: float,
    top_p: float,
) -> np.ndarray:
    mx = pytest.importorskip("mlx.core")

    scaled = mx.array(logits).astype(mx.float32) / (temperature + 1e-9)
    weights = mx.ones((scaled.shape[-1],), dtype=mx.float32)
    if token_ids:
        weights[mx.array(sorted(set(token_ids)), dtype=mx.int32)] = float(penalty)
    scaled = scaled / weights
    if top_p < 1.0:
        order = mx.argsort(-scaled)
        ordered = mx.take_along_axis(scaled, order, axis=-1)
        cumulative = mx.cumsum(mx.softmax(ordered), axis=-1)
        removed = cumulative > top_p
        removed[1:] = removed[:-1]
        removed[0] = False
        scaled = mx.put_along_axis(scaled, order, mx.where(removed, -mx.inf, ordered), axis=-1)
    return np.array(scaled)


@pytest.mark.parametrize(
    ("temperature", "penalty", "top_p", "token_ids"),
    [
        (0.7, 1.05, 0.9, _TOKEN_IDS),
        (1.0, 1.0, 1.0, _TOKEN_IDS),
        (1e-5, 1.2, 0.3, []),
        (0.7, 1.05, 0.9, [1]),
    ],
)
def test_filter_matches_torch_recipe(temperature, penalty, top_p, token_ids) -> None:
    pytest.importorskip("torch")
    logits = _logits()

    filtered = filter_logits(
        logits,
        token_ids,
        temperature=temperature,
        repetition_penalty=penalty,
        top_p=top_p,
    )

    assert np.array_equal(filtered, _torch_recipe(logits, token_ids, temperature, penalty, top_p))


@pytest.mark.parametrize(
    ("temperature", "penalty", "top_p", "token_ids"),
    [
        (0.7, 1.05, 0.9, _TOKEN_IDS),
        (1.0, 1.0, 1.0, _TOKEN_IDS),
        (1e-5, 1.2, 0.3, []),
    ],
)
def test_filter_matches_mlx_recipe(temperature, penalty, top_p, token_ids) -> None:
    pytest.importorskip("mlx.core")
    logits = _logits()

    filtered = filter_logits(
        logits,
        token_ids,
        temperature=temperature,
        repetition_penalty=penalty,
        top_p=top_p,
    )

    assert np.array_equal(filtered, _mlx_recipe(logits, token_ids, temperature, penalty, top_p))


def test_torch_and_mlx_paths_match_elementwise() -> None:
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from nanovllm_omni.engine.sampling import filter_logits_mlx, filter_logits_torch

    logits = _logits()
    kwargs = {
        "temperature": 0.7,
        "repetition_penalty": 1.05,
        "top_p": 0.9,
    }

    torch_out = filter_logits_torch(torch.tensor(logits), _TOKEN_IDS, **kwargs)
    mlx_out = filter_logits_mlx(mx.array(logits), _TOKEN_IDS, **kwargs)

    assert torch_out.dtype == torch.float32
    assert np.array_equal(torch_out.numpy(), np.array(mlx_out))
    if torch.backends.mps.is_available():
        moved = filter_logits_torch(torch.tensor(logits, device="mps"), _TOKEN_IDS, **kwargs)
        assert moved.device.type == "mps"
        assert torch.equal(moved.cpu(), torch_out)
