"""Replays a workload against an engine and timestamps every committed token."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from practice.contract import ContractChecker

TRIGGER_TOKEN = 4
DEADLINE_MS = 90_000

WARMUP = [
    {"request_id": "warmup-0", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warmup-1", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]


class ReplayTimeout(RuntimeError):
    """The replay passed the 90-second limit."""


class Clock:
    """Monotonic milliseconds since construction. Tests substitute a fake."""

    def __init__(self):
        self.start = time.perf_counter()

    def now(self) -> float:
        return (time.perf_counter() - self.start) * 1000

    def wait_until(self, target_ms: float) -> None:
        remaining = target_ms - self.now()
        if remaining > 0:
            time.sleep(remaining / 1000)


@dataclass
class Trial:
    token_ids: dict[str, list[int]] = field(default_factory=dict)
    scheduled_arrival_ms: dict[str, float] = field(default_factory=dict)
    commit_ms: dict[str, list[float]] = field(default_factory=dict)


def replay(engine, fixture: list[dict], clock=None) -> Trial:
    """Run one timed replay. The engine must be freshly created."""
    trial = Trial()
    checker = ContractChecker()
    steady = {r["request_id"] for r in fixture if r.get("steady")}

    # Entries are (scheduled time, fixture position, request), so sorting gives
    # time order with ties broken by fixture order.
    pending, held = [], []
    for position, request in enumerate(fixture):
        entry = (float(request["arrival_ms"]), position, request)
        waits_for_trigger = bool(steady) and request["request_id"] not in steady
        (held if waits_for_trigger else pending).append(entry)
    pending.sort(key=lambda entry: entry[:2])

    clock = clock or Clock()

    def emit(request_id: str, token_id: int) -> None:
        now = clock.now()
        checker.on_emit(request_id, token_id)
        trial.token_ids[request_id].append(token_id)
        trial.commit_ms[request_id].append(now)
        if held and request_id in steady and len(trial.token_ids[request_id]) == TRIGGER_TOKEN:
            pending.extend((now + offset, pos, req) for offset, pos, req in held)
            pending.sort(key=lambda entry: entry[:2])
            held.clear()

    while pending or held or checker.outstanding:
        if not checker.outstanding:
            if not pending:
                raise ValueError("Steady streams finished without firing the trigger")
            clock.wait_until(pending[0][0])

        now = clock.now()
        arrivals = []
        while pending and pending[0][0] <= now:
            scheduled, _, request = pending.pop(0)
            request_id = request["request_id"]
            trial.token_ids[request_id] = []
            trial.commit_ms[request_id] = []
            trial.scheduled_arrival_ms[request_id] = scheduled
            # Only the four published fields; the steady label stays hidden.
            arrivals.append(
                {
                    "request_id": request_id,
                    "arrival_ms": scheduled,
                    "prompt_ids": list(request["prompt_ids"]),
                    "output_tokens": request["output_tokens"],
                }
            )
        if not arrivals and not checker.outstanding:
            continue  # the sleep ended slightly early

        checker.begin_step(arrivals)
        engine.step(arrivals, emit)
        checker.end_step(engine)
        if clock.now() > DEADLINE_MS:
            raise ReplayTimeout(f"Replay exceeded {DEADLINE_MS / 1000:.0f} seconds")
    return trial
