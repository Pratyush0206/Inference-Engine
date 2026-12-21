"""Target-only reference engine, following the brief's baseline rules exactly."""

from __future__ import annotations

from collections import deque
from typing import Callable

from engine.executor import Executor, lowest_argmax
from engine.state import RequestState


class BaselineEngine:
    """FIFO admission; each step decodes every stream, then prefills one chunk."""

    def __init__(self, context):
        self.executor = Executor(context.target, context.device)
        self.max_active = context.max_active
        self.queue: deque[RequestState] = deque()
        self.active: list[RequestState] = []  # kept in admission order

    @property
    def active_count(self) -> int:
        return len(self.active)

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.queue.extend(RequestState.from_request(r) for r in arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.popleft())

        # Chosen before prefill runs, so a request that finishes prefill in this
        # step does not also decode in it.
        for state in [s for s in self.active if s.decoding]:
            self._commit(state, self.executor.decode(state), emit)

        prefilling = next((s for s in self.active if s.in_prefill), None)
        if prefilling is not None:
            logits = self.executor.prefill_chunk(prefilling)
            if logits is not None:
                self._commit(prefilling, logits, emit)

        self.active = [s for s in self.active if not s.done]

    @staticmethod
    def _commit(state: RequestState, logits, emit: Callable[[str, int], None]) -> None:
        token = lowest_argmax(logits)
        state.committed.append(token)
        emit(state.request_id, token)
