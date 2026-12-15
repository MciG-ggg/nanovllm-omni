"""Torch and MLX text filters share one fp32 mask at the deploy top-p."""

from __future__ import annotations

import numpy as np
import pytest

from nanovllm_omni.backend.sampling import filter_logits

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
    from nanovllm_omni.backend.sampling import filter_logits_mlx, filter_logits_torch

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


def _case(
    rng: np.random.Generator, width: int, half: bool
) -> tuple[np.ndarray, list[int], float, float, float]:
    """One random logit row, history, temperature, penalty, and top-p."""
    scale = float(rng.uniform(0.1, 40.0))
    if half:
        logits = rng.standard_normal(width).astype(np.float16).astype(np.float32) * np.float32(
            scale
        )
    else:
        logits = rng.standard_normal(width).astype(np.float32) * np.float32(scale)
    if width >= 8:
        logits[1] = logits[0]
        logits[4] = logits[3] = logits[2]
    count = int(rng.integers(0, min(32, width) + 1))
    token_ids = [] if count == 0 else rng.integers(0, width, size=count).tolist()
    temperature = float(rng.choice([1e-5, 0.2, 0.7, 1.0, 1.3, 2.0, 2.5]))
    penalty = float(rng.choice([0.8, 1.0, 1.05, 1.2, 1.5]))
    top_p = float(rng.choice([1.0, 0.9999, 0.999, 0.95, 0.85, 0.5, 0.1, 1e-3]))
    return logits, token_ids, temperature, penalty, top_p


def _equal_logits(left: np.ndarray, right: np.ndarray) -> tuple[int, int, float]:
    """Mask flips, other mismatches, and the largest finite absolute difference."""
    both_ninf = np.isneginf(left) & np.isneginf(right)
    swaps = int(np.sum(np.isneginf(left) ^ np.isneginf(right)))
    finite = np.isfinite(left) & np.isfinite(right)
    finite_diff = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.0
    finite_mismatch = int(np.sum(finite & (left != right)))
    other = int(left.size - int(np.sum(finite & (left == right))) - int(np.sum(both_ninf)) - swaps)
    return swaps, other + finite_mismatch, finite_diff


def _track_outputs(
    logits: np.ndarray, token_ids: list[int], kwargs: dict[str, float]
) -> dict[str, np.ndarray]:
    """CPU, MLX, and MPS when present. Each value is a float32 filter result."""
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from nanovllm_omni.backend.sampling import filter_logits_mlx, filter_logits_torch

    cpu = filter_logits_torch(torch.tensor(logits), token_ids, **kwargs)
    assert cpu.dtype == torch.float32
    outputs = {
        "cpu": cpu.numpy(),
        "mlx": np.array(filter_logits_mlx(mx.array(logits), token_ids, **kwargs)),
    }
    if torch.backends.mps.is_available():
        moved = filter_logits_torch(torch.tensor(logits, device="mps"), token_ids, **kwargs)
        assert moved.device.type == "mps"
        outputs["mps"] = moved.cpu().numpy()
    return outputs


def _assert_tracks(outputs: dict[str, np.ndarray], *, allow_tail_flips: bool) -> None:
    """Pairwise CPU / MPS / MLX. Kept finite logits are identical."""
    names = list(outputs)
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            flips, other, difference = _equal_logits(outputs[names[left]], outputs[names[right]])
            assert other == 0
            assert difference == 0.0
            if not allow_tail_flips:
                assert flips == 0


def test_deploy_top_p_has_no_cross_track_flips() -> None:
    """Width 49280 and top_p 0.85: the deploy gate is zero mask flips."""
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(49280).astype(np.float32) * np.float32(8)
    token_ids = [3, 7, 11, 60, 0]
    for kwargs in (
        {"temperature": 0.7, "repetition_penalty": 1.0, "top_p": 0.85},
        {"temperature": 2.0, "repetition_penalty": 1.5, "top_p": 0.85},
    ):
        _assert_tracks(_track_outputs(logits, token_ids, kwargs), allow_tail_flips=False)


def test_device_filters_agree_across_tracks() -> None:
    """400 rows. Only top_p 0.9999 may flip a tail token. Kept logits stay identical."""
    rng = np.random.default_rng(0)
    cases = 400
    widths = (8, 16, 64, 512, 4096, 49280)
    top_ps = (0.9999, 0.999, 0.85, 0.95, 0.5, 0.1, 1e-3)
    wide_deploy = 0
    for index in range(cases):
        width = widths[index % len(widths)]
        top_p = top_ps[(index // len(widths)) % len(top_ps)]
        logits, token_ids, temperature, penalty, _ = _case(rng, width, half=index % 2 == 1)
        if index == 5:
            temperature, penalty, top_p = 2.0, 1.5, 0.9999
        kwargs = {
            "temperature": temperature,
            "repetition_penalty": penalty,
            "top_p": top_p,
        }
        _assert_tracks(_track_outputs(logits, token_ids, kwargs), allow_tail_flips=top_p == 0.9999)
        if top_p == 0.85 and width == 49280:
            wide_deploy += 1

    assert wide_deploy > 0


def test_top_p_keeps_the_boundary_token_and_the_earlier_tie() -> None:
    """An exact cumulative keeps the next token. Equal logits keep the lower index."""
    logits = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    kwargs = {"temperature": 1.0, "repetition_penalty": 1.0, "top_p": 1.0 / 3.0}
    expected = np.array([0.0, 0.0, -np.inf], dtype=np.float32)
    for actual in _track_outputs(logits, [], kwargs).values():
        assert np.array_equal(actual, expected)

    tied = np.array([5.0, 5.0, -20.0, -20.0], dtype=np.float32)
    tied_kwargs = {"temperature": 1.0, "repetition_penalty": 1.0, "top_p": 0.5}
    tied_expected = np.array([5.0, 5.0, -np.inf, -np.inf], dtype=np.float32)
    for actual in _track_outputs(tied, [], tied_kwargs).values():
        assert np.array_equal(actual, tied_expected)
