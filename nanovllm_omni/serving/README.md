# Serving

## Gotchas

- ``BatchGate.submit`` admits the request into the engine immediately and waits
  on its own ``Future``. A single drain thread calls ``engine.step()``; there is
  no gate-level batch to collect.
- The batch window now defaults to **0 ms**: a request is admitted by the next
  step, matching vLLM's engine loop. Set ``--batch-window-ms`` only to delay the
  next step after an arrival.
- ``--max-batch`` is a legacy cap on requests in flight, not on one step's
  batch size. A step's size comes from the scheduler's ``max_num_seqs``.
- The closing ``concurrency_histogram`` counts completed requests by in-flight
  concurrency. It is not a step-batch-size histogram; the ``sched`` lines carry
  the scheduler's batch composition. The ``batch_size`` field on each
  ``step_idx`` line is the number of requests completed in that step.
