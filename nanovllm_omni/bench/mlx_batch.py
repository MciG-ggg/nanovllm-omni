"""MLX dense-batch timings. ``python -m nanovllm_omni.bench.mlx_batch --help``."""

from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace

SMOLVLM = os.path.expanduser("~/models/smolvlm-500m-instruct")
THINKER = os.path.expanduser("~/models/minimind-3o/mlx-thinker")
DECODE_STEPS = 32
PROMPTS = (
    "你好。",
    "介绍一下你自己。",
    "请用三句话说明什么是连续批处理。",
    "什么是 paged attention？它解决什么问题？请简短回答。",
)


def _p50(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def _print_row(batch: int, ttft: list[float], decode: list[float]) -> None:
    ttft_p50 = _p50(ttft)
    decode_p50 = _p50(decode)
    tokens_per_s = DECODE_STEPS * batch / decode_p50
    print(
        f"bs={batch} ttft_p50_ms={ttft_p50 * 1e3:.3f} "
        f"decode_p50_ms={decode_p50 * 1e3:.3f} tok_s={tokens_per_s:.2f}"
    )


def _rows(encoded: list[list[int]], batch: int) -> list[list[int]]:
    """The first ``batch`` prompts, cycling the four texts once the list runs out."""
    return [list(encoded[index % len(encoded)]) for index in range(batch)]


def _prefill(runner: object, token_ids: list[int], batch: int) -> tuple[float, int]:
    import mlx.core as mx

    runner._cache = None
    sequences = [SimpleNamespace(token_ids=list(token_ids), last_token=None) for _ in range(batch)]
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill(sequences)
    logits = runner.forward(input_ids, positions, True)
    mx.eval(logits)
    elapsed = time.perf_counter() - started
    return elapsed, int(mx.argmax(logits[0]).item())


def _decode(runner: object, token_ids: list[int], token: int, batch: int) -> float:
    import mlx.core as mx

    sequences = [SimpleNamespace(token_ids=list(token_ids), last_token=token) for _ in range(batch)]
    started = time.perf_counter()
    current = token
    for _ in range(DECODE_STEPS):
        for sequence in sequences:
            sequence.token_ids.append(current)
            sequence.last_token = current
        input_ids, positions = runner.prepare_decode(sequences)
        logits = runner.forward(input_ids, positions, False)
        mx.eval(logits)
        current = int(mx.argmax(logits[0]).item())
    return time.perf_counter() - started


def _prefill_rows(runner: object, rows: list[list[int]]) -> tuple[float, list[int]]:
    """One left-padded prefill. Each row keeps its own greedy token."""
    import mlx.core as mx

    runner._cache = None
    sequences = [SimpleNamespace(token_ids=list(row), last_token=None) for row in rows]
    started = time.perf_counter()
    input_ids, positions = runner.prepare_prefill(sequences)
    logits = runner.forward(input_ids, positions, True)
    mx.eval(logits)
    elapsed = time.perf_counter() - started
    tokens = [int(mx.argmax(logits[index]).item()) for index in range(len(rows))]
    return elapsed, tokens


def _decode_rows(runner: object, rows: list[list[int]], tokens: list[int]) -> float:
    """32 decode steps. Each row appends its own argmax; ``sample()`` is not called."""
    import mlx.core as mx

    sequences = [
        SimpleNamespace(token_ids=list(row), last_token=token)
        for row, token in zip(rows, tokens, strict=True)
    ]
    currents = list(tokens)
    started = time.perf_counter()
    for _ in range(DECODE_STEPS):
        for sequence, current in zip(sequences, currents, strict=True):
            sequence.token_ids.append(current)
            sequence.last_token = current
        input_ids, positions = runner.prepare_decode(sequences)
        logits = runner.forward(input_ids, positions, False)
        mx.eval(logits)
        currents = [int(mx.argmax(logits[index]).item()) for index in range(len(sequences))]
    return time.perf_counter() - started


def _measure_ragged(
    runner: object, encoded: list[list[int]], batches: tuple[int, ...], cache: str
) -> None:
    """Warmup 2, then 5 alternating rounds. TTFT is the longest row, not the mean."""
    print("shape", "ragged", "cache", cache, "sample", False, "dtype", "float16")
    for batch in batches:
        lengths = [len(row) for row in _rows(encoded, batch)]
        print(f"bs={batch} lengths={lengths} max_len={max(lengths)}")
    for _ in range(2):
        for batch in batches:
            rows = _rows(encoded, batch)
            _, tokens = _prefill_rows(runner, rows)
            _decode_rows(runner, rows, tokens)
    measured = {batch: ([], []) for batch in batches}
    for run in range(5):
        order = batches if run % 2 == 0 else tuple(reversed(batches))
        for batch in order:
            rows = _rows(encoded, batch)
            elapsed, tokens = _prefill_rows(runner, rows)
            measured[batch][0].append(elapsed)
            measured[batch][1].append(_decode_rows(runner, rows, tokens))
    for batch in batches:
        ttft, decode = measured[batch]
        _print_row(batch, ttft, decode)


def _smolvlm() -> None:
    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig
    from nanovllm_omni.models.smolvlm.vlm_mlx import MlxVlmSupport, SmolVlmMlxFamily

    runner = MlxBackend().make_stage_runner(
        object, MlxConfig(model_path=SMOLVLM), family=SmolVlmMlxFamily()
    )
    token_ids = MlxVlmSupport(runner).encode("Say hello.", [])[0][0].tolist()
    print("prompt_tokens", len(token_ids), "cache", "mlx_vlm.BatchKVCache", "sample", False)
    for batch in (1, 2, 4):
        for _ in range(2):
            _prefill(runner, token_ids, batch)
            _decode(runner, token_ids, 0, batch)
    for batch in (1, 2, 4):
        ttft = []
        decode = []
        for _ in range(5):
            elapsed, token = _prefill(runner, token_ids, batch)
            ttft.append(elapsed)
            decode.append(_decode(runner, token_ids, token, batch))
        _print_row(batch, ttft, decode)


def _smolvlm_ragged() -> None:
    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig
    from nanovllm_omni.models.smolvlm.vlm_mlx import MlxVlmSupport, SmolVlmMlxFamily

    runner = MlxBackend().make_stage_runner(
        object, MlxConfig(model_path=SMOLVLM), family=SmolVlmMlxFamily()
    )
    support = MlxVlmSupport(runner)
    encoded = [support.encode(text, [])[0][0].tolist() for text in PROMPTS]
    _measure_ragged(runner, encoded, (1, 2, 4, 8), "mlx_vlm.BatchKVCache")


def _thinker() -> None:
    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig

    runner = MlxBackend().make_stage_runner(object, MlxConfig(model_path=THINKER, dtype="float16"))
    token_ids = list(runner.tokenizer.encode("你好。"))
    print("prompt_tokens", len(token_ids), "cache", "mlx_lm.BatchKVCache", "sample", False)
    batches = (1, 2, 4, 8)
    for batch in batches:
        _prefill(runner, token_ids, batch)
    measured: dict[int, tuple[list[float], list[float]]] = {batch: ([], []) for batch in batches}
    for run in range(5):
        order = batches if run % 2 == 0 else tuple(reversed(batches))
        for batch in order:
            elapsed, token = _prefill(runner, token_ids, batch)
            measured[batch][0].append(elapsed)
            measured[batch][1].append(_decode(runner, token_ids, token, batch))
    for batch in batches:
        ttft, decode = measured[batch]
        _print_row(batch, ttft, decode)


def _thinker_ragged() -> None:
    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig

    runner = MlxBackend().make_stage_runner(object, MlxConfig(model_path=THINKER, dtype="float16"))
    encoded = [list(runner.tokenizer.encode(text)) for text in PROMPTS]
    _measure_ragged(runner, encoded, (1, 2, 4, 8), "mlx_lm.BatchKVCache")


def _vlm_mem() -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from nanovllm_omni.backend.mlx_backend import MlxBackend
    from nanovllm_omni.backend.mlx_runner import MlxConfig
    from nanovllm_omni.models.smolvlm.vlm_mlx import SmolVlmMlxFamily

    base = mx.get_active_memory()
    runner = MlxBackend().make_stage_runner(
        object, MlxConfig(model_path=SMOLVLM), family=SmolVlmMlxFamily()
    )
    token_ids = mx.array([[128000, 100, 200, 300]], dtype=mx.int32)
    runner._left_padding = [0]
    runner._cache = None
    logits = runner.forward(token_ids, None, True)
    mx.eval(logits)
    flat = [array for _, array in tree_flatten(runner._model.parameters())]
    print("after_forward_active_mib", round((mx.get_active_memory() - base) / 2**20, 1))
    print("param_mib", round(sum(array.nbytes for array in flat) / 2**20, 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=("smolvlm", "thinker", "vlm-mem"))
    parser.add_argument("--shape", choices=("repeat", "ragged"), default="repeat")
    args = parser.parse_args()
    if args.which == "smolvlm":
        _smolvlm_ragged() if args.shape == "ragged" else _smolvlm()
    elif args.which == "thinker":
        _thinker_ragged() if args.shape == "ragged" else _thinker()
    else:
        _vlm_mem()


if __name__ == "__main__":
    main()
