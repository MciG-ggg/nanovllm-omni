"""HTTP bench parser: token totals come from ``scheduled_tokens``."""

from __future__ import annotations

from tools.bench_http_batch import _parse_wave


def test_parse_wave_sums_scheduled_tokens_not_batch_size() -> None:
    text = (
        "request_latency_ms=1.000 prompt_words=2 thinker_ms=0.500\n"
        "sched batch_size=2 waiting=0 running=0 prefill=2 decode=0 scheduled_tokens=8\n"
        "sched batch_size=1 waiting=0 running=1 prefill=0 decode=1 scheduled_tokens=4\n"
    )

    parsed = _parse_wave(text)

    assert parsed["tokens"] == 12
