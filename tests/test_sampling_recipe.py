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
    temperature = float(rng.choice([1e-5, 0.2, 0.7, 1.0, 1.3, 2.5]))
    penalty = float(rng.choice([0.8, 1.0, 1.05, 1.2, 1.5]))
    top_p = float(rng.choice([1.0, 0.999, 0.95, 0.9, 0.5, 0.3, 0.1, 1e-4]))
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


def test_device_filters_match_the_numpy_oracle() -> None:
    """400 random rows. A mask flip is one token whose cumulative is 1 ulp from top-p."""
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from nanovllm_omni.engine.sampling import filter_logits_mlx, filter_logits_torch

    rng = np.random.default_rng(0)
    cases = 400
    mismatches = {"cpu": 0, "mps": 0, "mlx": 0}
    finite_diff = {"cpu": 0.0, "mps": 0.0, "mlx": 0.0}
    mask_flips = {"cpu": 0, "mps": 0, "mlx": 0}
    boundary_gap = {"cpu": 0.0, "mps": 0.0, "mlx": 0.0}
    for index in range(cases):
        width = int(rng.choice([32, 64, 128, 256, 1024, 4096, 8192]))
        logits, token_ids, temperature, penalty, top_p = _case(rng, width, half=index % 2 == 1)
        kwargs = {
            "temperature": temperature,
            "repetition_penalty": penalty,
            "top_p": top_p,
        }
        expected = filter_logits(logits, token_ids, **kwargs)
        outputs = {
            "cpu": filter_logits_torch(torch.tensor(logits), token_ids, **kwargs).numpy(),
            "mlx": np.array(filter_logits_mlx(mx.array(logits), token_ids, **kwargs)),
        }
        if torch.backends.mps.is_available():
            moved = filter_logits_torch(torch.tensor(logits, device="mps"), token_ids, **kwargs)
            outputs["mps"] = moved.cpu().numpy()
        for name, actual in outputs.items():
            flips, other, difference = _equal_logits(expected, actual)
            if flips or other:
                mismatches[name] += 1
                mask_flips[name] += flips
                finite_diff[name] = max(finite_diff[name], difference)
                boundary_gap[name] = max(
                    boundary_gap[name], _cut_gap(logits, token_ids, kwargs, expected, actual)
                )
                assert other == 0
                assert flips == 1

    assert all(count <= 1 for count in mismatches.values())
    assert mask_flips == mismatches
    assert finite_diff == {"cpu": 0.0, "mps": 0.0, "mlx": 0.0}
    assert all(gap <= np.finfo(np.float32).eps for gap in boundary_gap.values())


def _cut_gap(
    logits: np.ndarray,
    token_ids: list[int],
    kwargs: dict[str, float],
    expected: np.ndarray,
    actual: np.ndarray,
) -> float:
    """Distance from ``top_p`` of the cumulative that decided the flipped token."""
    scaled = np.array(logits, dtype=np.float32, copy=True)
    scaled /= np.float32(kwargs["temperature"]) + np.float32(1e-9)
    if token_ids:
        scaled[np.array(list(set(token_ids)), dtype=np.int64)] /= np.float32(
            kwargs["repetition_penalty"]
        )
    order = np.argsort(-scaled, kind="stable")
    ordered = scaled[order]
    shifted = ordered - ordered.max()
    exponent = np.exp(shifted)
    cumulative = np.cumsum(exponent / exponent.sum())
    limit = np.float32(kwargs["top_p"])
    position = int(np.flatnonzero(np.isneginf(expected) ^ np.isneginf(actual))[0])
    slot = int(np.flatnonzero(order == position)[0])
    if slot == 0:
        return np.inf
    return float(abs(cumulative[slot - 1] - limit))


def test_top_p_keeps_the_boundary_token_and_the_earlier_tie() -> None:
    """An exact cumulative keeps the next token. Equal logits keep the lower index."""
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from nanovllm_omni.engine.sampling import filter_logits_mlx, filter_logits_torch

    # ``np.exp`` of these two logits, divided by their sum, is exactly 0.5 in fp32.
    logits = np.array([0.0, np.float32(-7.999999951380232e-08), -40.0], dtype=np.float32)
    kwargs = {"temperature": 1.0, "repetition_penalty": 1.0, "top_p": 0.5}

    expected = filter_logits(logits, [], **kwargs)
    torch_out = filter_logits_torch(torch.tensor(logits), [], **kwargs).numpy()
    mlx_out = np.array(filter_logits_mlx(mx.array(logits), [], **kwargs))

    assert np.array_equal(
        expected, np.array([0.0, np.float32(-7.999999951380232e-08), -np.inf], dtype=np.float32)
    )
    assert np.array_equal(torch_out, expected)
    assert np.array_equal(mlx_out, expected)

    tied = np.array([5.0, 5.0, -20.0, -20.0], dtype=np.float32)
    tied_kwargs = {"temperature": 1.0, "repetition_penalty": 1.0, "top_p": 0.5}
    tied_expected = filter_logits(tied, [], **tied_kwargs)
    assert np.array_equal(tied_expected, np.array([5.0, 5.0, -np.inf, -np.inf], dtype=np.float32))
    assert np.array_equal(
        filter_logits_torch(torch.tensor(tied), [], **tied_kwargs).numpy(), tied_expected
    )
    assert np.array_equal(
        np.array(filter_logits_mlx(mx.array(tied), [], **tied_kwargs)), tied_expected
    )
