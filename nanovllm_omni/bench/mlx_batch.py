"""MLX dense-batch timings. ``python -m nanovllm_omni.bench.mlx_batch --help``."""

from __future__ import annotations

import argparse
import os
import time
from types import SimpleNamespace

SMOLVLM = os.path.expanduser("~/models/smolvlm-500m-instruct")
THINKER = os.path.expanduser("~/models/minimind-3o/mlx-thinker")
DECODE_STEPS = 32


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


def _smolvlm() -> None:
    from nanovllm_omni.models.smolvlm.vlm_mlx import MlxVlmConfig, MlxVlmStageRunner, MlxVlmSupport

    runner = MlxVlmStageRunner(object, MlxVlmConfig(model_path=SMOLVLM))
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


def _vlm_mem() -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from nanovllm_omni.models.smolvlm.vlm_mlx import MlxVlmConfig, MlxVlmStageRunner

    base = mx.get_active_memory()
    runner = MlxVlmStageRunner(object, MlxVlmConfig(model_path=SMOLVLM))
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
    which = parser.parse_args().which
    if which == "smolvlm":
        _smolvlm()
    elif which == "thinker":
        _thinker()
    else:
        _vlm_mem()


if __name__ == "__main__":
    main()
