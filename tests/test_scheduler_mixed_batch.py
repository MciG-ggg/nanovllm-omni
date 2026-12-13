"""Fork scheduler: one ``schedule()`` mixes running decode with waiting prefill.

The scheduler is CPU-only; ``postprocess`` consumes one dummy token per
sequence after each step, exactly as the engine does after sampling.
"""

from __future__ import annotations

import types

import pytest
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams

EOS = -1
BLOCK_SIZE = 4


@pytest.fixture(autouse=True)
def _sequence_block_size():
    # BlockManager allocates from ``Sequence.block_size``; production sets it
    # from the config, and these tests use 4 so chunk boundaries are visible.
    previous = Sequence.block_size
    Sequence.block_size = BLOCK_SIZE
    yield
    Sequence.block_size = previous


def _config(
    *,
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 16,
    num_kvcache_blocks: int = 64,
    kvcache_block_size: int = 4,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        eos=EOS,
        kvcache_block_size=kvcache_block_size,
        num_kvcache_blocks=num_kvcache_blocks,
    )


def _sequence(length: int, *, token: int = 1, max_tokens: int = 64) -> Sequence:
    return Sequence(
        [token] * length,
        SamplingParams(temperature=1.0, max_tokens=max_tokens, ignore_eos=True),
    )


def _step(scheduler: Scheduler) -> list[Sequence]:
    seqs = scheduler.schedule()
    scheduler.postprocess(seqs, [0] * len(seqs))
    return seqs


def test_running_decode_and_new_prefill_share_one_step():
    scheduler = Scheduler(_config())
    running = _sequence(4)
    joining = _sequence(4)
    scheduler.add(running)

    assert _step(scheduler) == [running]
    assert running.status is SequenceStatus.RUNNING

    scheduler.add(joining)
    seqs = _step(scheduler)

    assert seqs[0] is running and seqs[1] is joining
    assert running.is_prefill is False
    assert joining.is_prefill is True


def test_chunked_prefill_runs_with_a_decode_every_step():
    scheduler = Scheduler(_config(max_num_batched_tokens=4))
    short = _sequence(2)
    long = _sequence(10, token=2)
    scheduler.add(short)
    _step(scheduler)

    scheduler.add(long)
    chunks = []
    steps = 0
    while long.num_cached_tokens < long.num_prompt_tokens:
        seqs = scheduler.schedule()
        steps += 1
        widths = {seq: seq.num_scheduled_tokens for seq in seqs}
        assert sum(widths.values()) <= 4
        if long in seqs:
            assert short in seqs
            chunks.append(widths[long])
        scheduler.postprocess(seqs, [0] * len(seqs))
        assert steps < 10

    assert sum(chunks) == 10
    assert max(chunks) <= 3


def test_any_waiting_request_can_be_chunked_not_just_the_head():
    scheduler = Scheduler(_config(max_num_batched_tokens=15, max_num_seqs=2))
    first = _sequence(10, token=1)
    second = _sequence(10, token=2)
    scheduler.add(first)
    scheduler.add(second)

    seqs = scheduler.schedule()

    assert seqs == [first, second]
    assert first.num_scheduled_tokens == 10
    assert second.num_scheduled_tokens == 5
    assert first.is_prefill is True and second.is_prefill is True


def test_token_budget_is_never_exceeded():
    scheduler = Scheduler(_config(max_num_batched_tokens=7, max_num_seqs=4))
    for token, length in enumerate((3, 9, 13), start=1):
        scheduler.add(_sequence(length, token=token, max_tokens=2))

    for _ in range(40):
        if scheduler.is_finished():
            break
        seqs = scheduler.schedule()
        assert sum(seq.num_scheduled_tokens for seq in seqs) <= 7
        assert len(seqs) <= 4
        scheduler.postprocess(seqs, [0] * len(seqs))
    assert scheduler.is_finished()


def test_finished_request_leaves_in_the_step_it_finishes():
    scheduler = Scheduler(_config())
    only = _sequence(4, max_tokens=1)
    scheduler.add(only)

    seqs = _step(scheduler)

    assert seqs == [only]
    assert only.status is SequenceStatus.FINISHED
    assert not scheduler.running and not scheduler.waiting
    assert scheduler.is_finished()


def test_decode_always_appends_the_sampled_token():
    """A decode step must not take the "chunk still running" continue."""
    scheduler = Scheduler(_config())
    seq = _sequence(4)
    scheduler.add(seq)
    _step(scheduler)

    for _ in range(3):
        tokens_before = seq.num_tokens
        cached_before = seq.num_cached_tokens
        seqs = scheduler.schedule()

        assert seqs == [seq]
        assert seq.is_prefill is False
        # The one uncached token is the row this step computes.
        assert seq.num_cached_tokens == seq.num_tokens - 1

        scheduler.postprocess(seqs, [0])

        assert seq.num_tokens == tokens_before + 1
        assert seq.num_cached_tokens == cached_before + 1


def test_partial_chunk_stays_waiting_then_completed_prefill_decodes():
    scheduler = Scheduler(_config(max_num_batched_tokens=4))
    seq = _sequence(6)
    scheduler.add(seq)

    first = scheduler.schedule()
    assert first == [seq]
    assert seq.num_scheduled_tokens == 4
    scheduler.postprocess(first, [0])
    assert seq in scheduler.waiting
    assert seq not in scheduler.running
    assert seq.num_cached_tokens == 4

    second = scheduler.schedule()
    assert second == [seq]
    assert seq.is_prefill is True
    assert seq.num_scheduled_tokens == 2
    scheduler.postprocess(second, [0])
    assert seq not in scheduler.waiting
    assert seq in scheduler.running
    assert seq.num_cached_tokens == 6
    assert seq.num_tokens == 7

    third = scheduler.schedule()
    assert third == [seq]
    assert seq.is_prefill is False
    assert seq.num_scheduled_tokens == 1


def test_preempt_returns_a_running_sequence_to_waiting():
    # 5 blocks of 4 tokens: two 8-token prompts plus the first decode's
    # append fill the pool, so the next block-crossing append preempts.
    scheduler = Scheduler(_config(num_kvcache_blocks=5, max_num_batched_tokens=16))
    first = _sequence(8)
    second = _sequence(8, token=2)
    scheduler.add(first)
    _step(scheduler)
    scheduler.add(second)
    _step(scheduler)
    assert set(scheduler.running) == {first, second}
    assert not scheduler.block_manager.free_block_ids

    seqs = scheduler.schedule()

    assert first in seqs and first.is_prefill is False
    assert second.status is SequenceStatus.WAITING
    assert second in scheduler.waiting
    assert second.num_cached_tokens == 0
    assert second.block_table == []


def test_legacy_mode_keeps_prefill_and_decode_in_separate_steps():
    scheduler = Scheduler(_config(), mixed_batch=False)
    running = _sequence(4)
    scheduler.add(running)
    _step(scheduler)
    scheduler.add(_sequence(4))

    seqs = scheduler.schedule()

    assert len(seqs) == 1
    assert seqs[0].is_prefill is True


def test_unallocatable_head_is_skipped_for_a_fitting_request():
    scheduler = Scheduler(_config(num_kvcache_blocks=3))
    head = _sequence(20, token=1, max_tokens=4)
    fitting = _sequence(4, token=2, max_tokens=4)
    scheduler.add(head)
    scheduler.add(fitting)

    seqs = scheduler.schedule()

    assert seqs == [fitting]
    assert list(scheduler.waiting)[0] is head


def test_budget_exhaustion_stops_instead_of_skipping():
    scheduler = Scheduler(_config(max_num_batched_tokens=4))
    head = _sequence(8, token=1, max_tokens=4)
    later = _sequence(4, token=2, max_tokens=4)
    scheduler.add(head)
    scheduler.add(later)

    seqs = scheduler.schedule()

    assert seqs == [head]
    assert head.num_scheduled_tokens == 4
    assert list(scheduler.waiting) == [head, later]


def test_max_num_seqs_stops_instead_of_skipping():
    scheduler = Scheduler(_config(max_num_seqs=1))
    first = _sequence(4, token=1, max_tokens=4)
    second = _sequence(4, token=2, max_tokens=4)
    scheduler.add(first)
    scheduler.add(second)

    seqs = scheduler.schedule()

    assert seqs == [first]
    assert list(scheduler.waiting) == [second]


def test_skipped_request_is_admitted_after_blocks_are_released():
    scheduler = Scheduler(_config(num_kvcache_blocks=5, max_num_batched_tokens=64, max_num_seqs=4))
    blocker = _sequence(8, token=1, max_tokens=16)
    scheduler.add(blocker)
    _step(scheduler)
    assert blocker in scheduler.running

    head = _sequence(20, token=2, max_tokens=4)
    second = _sequence(4, token=3, max_tokens=2)
    scheduler.add(head)
    scheduler.add(second)

    seqs = scheduler.schedule()
    assert seqs[-1] is second
    assert head not in seqs
    assert list(scheduler.waiting)[0] is head
    scheduler.postprocess(seqs, [0] * len(seqs))

    blocker.max_tokens = blocker.num_completion_tokens + 1
    second.max_tokens = second.num_completion_tokens + 1
    for _ in range(4):
        batch = scheduler.schedule()
        scheduler.postprocess(batch, [0] * len(batch))
        if head in batch:
            break

    assert head.block_table
    assert head.num_cached_tokens == 20
    assert head.status is SequenceStatus.RUNNING


def test_partial_chunk_keeps_cached_contiguous_across_steps():
    scheduler = Scheduler(_config(max_num_batched_tokens=4))
    seq = _sequence(10, token=1, max_tokens=4)
    scheduler.add(seq)

    widths = []
    for expected_cached in (4, 8):
        batch = scheduler.schedule()
        widths.append(seq.num_scheduled_tokens)
        scheduler.postprocess(batch, [0])
        assert seq.num_cached_tokens == expected_cached
        assert seq in scheduler.waiting
        assert seq not in scheduler.running

    batch = scheduler.schedule()
    widths.append(seq.num_scheduled_tokens)
    scheduler.postprocess(batch, [0])

    assert widths == [4, 4, 2]
    assert seq.num_cached_tokens == 10
    assert seq in scheduler.running


def test_skip_does_not_reorder_waiting_admissions():
    scheduler = Scheduler(_config(num_kvcache_blocks=4, max_num_batched_tokens=64))
    first = _sequence(4, token=1, max_tokens=4)
    blocked = _sequence(20, token=2, max_tokens=4)
    third = _sequence(4, token=3, max_tokens=4)
    for seq in (first, blocked, third):
        scheduler.add(seq)

    seqs = scheduler.schedule()

    assert seqs == [first, third]
    assert list(scheduler.waiting) == [blocked]
