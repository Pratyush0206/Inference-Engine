"""Decides which single forward the optimized engine runs next.

Every running stream should get its next token within `gap_target_ms`. Time left
over is spent on prefill, or on finishing a stream early when requests are
queued for a slot. With such a queue, prefill also pauses while `max_streams`
streams are running: each extra stream lengthens the round they all wait through,
and finishing streams is what lets the queue move. The decision uses only arrived requests and engine state.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.state import RequestState


@dataclass
class Decision:
    action: str  # "prefill" or "decode"
    state: RequestState
    reason: str


class Scheduler:
    def __init__(self, gap_target_ms: float, max_streams: int):
        self.gap_target_ms = gap_target_ms
        self.max_streams = max_streams
        # Starting estimates from T4 measurements; observe() keeps them current.
        self.cost_ms = {"prefill": 30.0, "decode": 20.0}
        self.last_prefill_ms = float("-inf")

    def observe(self, action: str, started_ms: float, finished_ms: float) -> None:
        """Update the running cost estimate after a forward."""
        self.cost_ms[action] += 0.1 * (finished_ms - started_ms - self.cost_ms[action])
        if action == "prefill":
            self.last_prefill_ms = finished_ms

    def _has_slack(self, now: float, extra_ms: float, waiting: list[RequestState]) -> bool:
        """Can we spend extra_ms first and still serve every stream in time?"""
        finish = now + extra_ms
        for state in waiting:
            finish += self.cost_ms["decode"]
            if finish > state.last_commit_ms + self.gap_target_ms:
                return False
        return True

    def choose(self, now: float, active: list[RequestState], queued: int) -> Decision:
        """Pick one forward. `active` is in admission order and never empty."""
        prefilling = [s for s in active if s.in_prefill]
        streams = sorted((s for s in active if s.decoding), key=lambda s: s.last_commit_ms)

        paused = queued and len(streams) >= self.max_streams
        if prefilling and not paused:
            oldest = prefilling[0]
            if not streams:
                return Decision("prefill", oldest, "no stream is running")
            if self._has_slack(now, self.cost_ms["prefill"], streams):
                return Decision("prefill", oldest, "streams have slack")
            # Without this, a full set of streams could block newcomers for good.
            if streams[0].last_commit_ms > self.last_prefill_ms:
                return Decision("prefill", oldest, "every stream advanced since the last chunk")

        most_overdue = streams[0]
        if queued:
            shortest = min(streams, key=lambda s: s.output_tokens - len(s.committed))
            others = [s for s in streams if s is not shortest]
            if shortest is not most_overdue and self._has_slack(
                now, self.cost_ms["decode"], others
            ):
                return Decision("decode", shortest, "finishing soonest frees a slot")
        return Decision("decode", most_overdue, "waited longest for a token")
