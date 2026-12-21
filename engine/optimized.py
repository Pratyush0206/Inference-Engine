"""Optimized engine: fast exact forwards, gap-aware scheduling, prefix reuse."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from engine.executor import CHUNK_TOKENS, lowest_argmax
from engine.prefix import PrefixCache
from engine.scheduler import Scheduler
from engine.state import RequestState


@dataclass(frozen=True)
class EngineConfig:
    graphs: str = "full"  # "full", "segmented" or "none"; the ablation uses "none"
    reuse_prefixes: bool = True
    # Chosen with experiments/simulate.py; nearby values score about the same.
    gap_target_ms: float = 100.0
    max_streams: int = 5


OPTIMIZED = EngineConfig()
ABLATION = EngineConfig(graphs="none")


def host_ms() -> float:
    return time.perf_counter() * 1000


class OptimizedEngine:
    """Runs one forward per step, so new arrivals are seen as early as possible."""

    def __init__(self, forward, max_active: int, config: EngineConfig, clock=host_ms):
        self.forward = forward
        self.max_active = max_active
        self.clock = clock
        self.scheduler = Scheduler(config.gap_target_ms, config.max_streams)
        self.prefixes = PrefixCache() if config.reuse_prefixes else None
        self.queue: deque[RequestState] = deque()
        self.active: list[RequestState] = []  # kept in admission order
        self.trace: list[dict] = []  # one record per decision
        self.started_ms = clock()

    @property
    def active_count(self) -> int:
        return len(self.active)

    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.queue.extend(RequestState.from_request(r) for r in arrivals)
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.popleft())
        if not self.active:
            return

        now = self.clock()
        decision = self.scheduler.choose(now, self.active, len(self.queue))
        state = decision.state
        record = {
            "at_ms": round(now - self.started_ms, 3),
            "action": decision.action,
            "request_id": state.request_id,
            "reason": decision.reason,
            "streams": sum(s.decoding for s in self.active),
            "prefilling": sum(s.in_prefill for s in self.active),
            "queued": len(self.queue),
        }
        if decision.action == "prefill":
            record["reused_tokens"] = self._prefill(state, emit)
        else:
            self._decode(state, emit)
        finished = self.clock()
        if not record.get("reused_tokens"):  # a reuse is not a typical chunk
            self.scheduler.observe(decision.action, now, finished)
        record["duration_ms"] = round(finished - now, 3)
        self.trace.append(record)
        self.active = [s for s in self.active if not s.done]

    def _prefill(self, state: RequestState, emit) -> int:
        """Advance one prompt by a chunk, or by a reused prefix. Returns tokens reused."""
        if state.cache is None:
            state.cache = self.forward.new_cache()
        match = self.prefixes.longest_match(state) if self.prefixes else None
        if match:
            length, entry = match
            reused, start = length - state.prefilled, state.prefilled
            state.cache[:, :, :, start:length].copy_(entry.cache[:, :, :, start:length])
            state.prefilled = length
            if not state.in_prefill:
                self._commit(state, entry.first_token, emit)
            return reused

        chunk = state.prompt_ids[state.prefilled : state.prefilled + CHUNK_TOKENS]
        logits = self.forward.run(chunk, state.cache, state.prefilled)
        state.prefilled += len(chunk)
        if self.prefixes:
            self.prefixes.store(state)
        if not state.in_prefill:
            token = lowest_argmax(logits)
            if self.prefixes:
                self.prefixes.store_first_token(state, token)
            self._commit(state, token, emit)
        else:
            # Nothing reads this chunk's logits, so wait for the GPU here. Otherwise
            # its cost would be missed now and charged to the next forward.
            self.forward.wait()
        return 0

    def _decode(self, state: RequestState, emit) -> None:
        cached = len(state.prompt_ids) + len(state.committed) - 1
        logits = self.forward.run([state.committed[-1]], state.cache, cached)
        self._commit(state, lowest_argmax(logits), emit)

    def _commit(self, state: RequestState, token: int, emit) -> None:
        state.committed.append(token)
        emit(state.request_id, token)
        state.last_commit_ms = self.clock()
