# Serving

## Gotchas

- ``BatchGate`` starts its batch window when the drain thread is idle, not at
  ``enqueued_at``. ``generate`` runs longer than the window, so an enqueue-time
  deadline has already expired when the next batch is collected, and the backlog
  runs one request at a time.
