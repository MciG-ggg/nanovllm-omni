"""Prefill-admission batching policy and scheduler wrapper."""

from __future__ import annotations

import types
from collections import deque

import pytest
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

from nanovllm_omni.engine import admission
from nanovllm_omni.engine.admission import AdmissionScheduler, PrefillAdmissionPolicy


def _config(*, max_num_seqs: int = 8, max_num_batched_tokens: int = 64):
    return types.SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        eos=-1,
        kvcache_block_size=4,
        num_kvcache_blocks=64,
    )


def _sequence(length: int = 4, *, token: int = 1) -> Sequence:
    return Sequence(
        [token] * length,
        SamplingParams(temperature=1.0, max_tokens=64, ignore_eos=True),
    )


def test_policy_defaults_off_for_empty_or_single_batch():
    assert PrefillAdmissionPolicy.from_extra({}) == PrefillAdmissionPolicy(0, 0.0, 0)
    policy = PrefillAdmissionPolicy.from_extra({"ar_prefill_admission_min_batch": 1})
    assert policy.min_batch == 1
    assert policy.should_defer(deque([object()]), deque([object()]), 100.0) is False


def test_policy_rejects_min_batch_without_positive_wait():
    with pytest.raises(ValueError, match="max_wait_ms > 0"):
        PrefillAdmissionPolicy.from_extra({"ar_prefill_admission_min_batch": 2})
    with pytest.raises(ValueError, match="max_wait_ms > 0"):
        PrefillAdmissionPolicy.from_extra(
            {"ar_prefill_admission_min_batch": 2, "ar_prefill_admission_max_wait_ms": 0}
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ar_prefill_admission_min_batch", -1),
        ("ar_prefill_admission_max_wait_ms", -1.0),
        ("ar_prefill_admission_min_running", -1),
        ("ar_prefill_admission_min_batch", "two"),
        ("ar_prefill_admission_max_wait_ms", True),
    ],
)
def test_policy_rejects_invalid_values(key: str, value: object):
    with pytest.raises(ValueError):
        PrefillAdmissionPolicy.from_extra({key: value})


def test_scheduler_defers_until_min_batch(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(admission.time, "monotonic", lambda: now[0])
    scheduler = AdmissionScheduler(
        _config(),
        policy=PrefillAdmissionPolicy(min_batch=2, max_wait_s=0.05),
    )
    running = _sequence()
    scheduler.add(running)
    scheduler.postprocess(scheduler.schedule(), [0])

    now[0] = 101.0
    first_waiting = _sequence(token=2)
    scheduler.add(first_waiting)
    deferred = scheduler.schedule()
    assert deferred == [running]
    assert list(scheduler.waiting) == [first_waiting]
    scheduler.postprocess(deferred, [0])

    now[0] = 101.01
    second_waiting = _sequence(token=3)
    scheduler.add(second_waiting)
    admitted = scheduler.schedule()

    assert first_waiting in admitted and second_waiting in admitted
    assert not scheduler.waiting


def test_scheduler_admits_after_oldest_wait_deadline(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(admission.time, "monotonic", lambda: now[0])
    scheduler = AdmissionScheduler(
        _config(),
        policy=PrefillAdmissionPolicy(min_batch=2, max_wait_s=0.05),
    )
    running = _sequence()
    scheduler.add(running)
    scheduler.postprocess(scheduler.schedule(), [0])

    now[0] = 101.0
    waiting = _sequence(token=2)
    scheduler.add(waiting)
    scheduler.postprocess(scheduler.schedule(), [0])
    assert list(scheduler.waiting) == [waiting]

    now[0] = 101.06
    admitted = scheduler.schedule()
    assert waiting in admitted
    assert not scheduler.waiting


def test_min_running_gate_only_defers_when_enough_existing_decodes(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(admission.time, "monotonic", lambda: now[0])
    scheduler = AdmissionScheduler(
        _config(),
        policy=PrefillAdmissionPolicy(min_batch=2, max_wait_s=1.0, min_running=2),
    )
    running = _sequence()
    scheduler.add(running)
    scheduler.postprocess(scheduler.schedule(), [0])

    now[0] = 100.001
    waiting = _sequence(token=2)
    scheduler.add(waiting)
    admitted = scheduler.schedule()

    assert waiting in admitted


def test_idle_single_request_is_not_delayed_by_min_batch_window(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(admission.time, "monotonic", lambda: now[0])
    scheduler = AdmissionScheduler(
        _config(),
        policy=PrefillAdmissionPolicy(min_batch=4, max_wait_s=0.05),
    )
    waiting = _sequence()
    now[0] = 100.001
    scheduler.add(waiting)
    admitted = scheduler.schedule()

    assert admitted == [waiting]
    assert not scheduler.waiting
