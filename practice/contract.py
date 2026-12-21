"""Checks every emit against the published adapter contract."""

from __future__ import annotations

MAX_COMMITS_PER_STEP = 8
MAX_ACTIVE = 8


class ContractViolation(RuntimeError):
    """The engine broke a rule that would cost the trace its correctness score."""


class ContractChecker:
    def __init__(self):
        self.budgets: dict[str, int] = {}
        self.counts: dict[str, int] = {}
        self.step_counts: dict[str, int] = {}
        self.in_step = False

    def begin_step(self, arrivals: list[dict]) -> None:
        for request in arrivals:
            self.budgets[request["request_id"]] = request["output_tokens"]
            self.counts[request["request_id"]] = 0
        self.step_counts = {}
        self.in_step = True

    def on_emit(self, request_id: str, token_id: int) -> None:
        if not self.in_step:
            raise ContractViolation(f"{request_id}: emit called outside step")
        if request_id not in self.budgets:
            raise ContractViolation(f"{request_id!r}: emit for an undelivered request")
        if type(token_id) is not int:  # rejects bool, numpy and tensor scalars
            raise ContractViolation(
                f"{request_id}: token must be a Python int, got {type(token_id).__name__}"
            )
        if self.counts[request_id] >= self.budgets[request_id]:
            raise ContractViolation(f"{request_id}: more tokens than its budget")
        self.counts[request_id] += 1
        self.step_counts[request_id] = self.step_counts.get(request_id, 0) + 1
        if self.step_counts[request_id] > MAX_COMMITS_PER_STEP:
            raise ContractViolation(
                f"{request_id}: more than {MAX_COMMITS_PER_STEP} commits in one step"
            )

    def end_step(self, engine) -> None:
        self.in_step = False
        streaming = sum(0 < n < self.budgets[r] for r, n in self.counts.items())
        active = max(streaming, getattr(engine, "active_count", 0))
        if active > MAX_ACTIVE:
            raise ContractViolation(f"{active} active requests; the limit is {MAX_ACTIVE}")

    @property
    def outstanding(self) -> int:
        """Delivered requests that still owe tokens."""
        return sum(self.counts[r] < budget for r, budget in self.budgets.items())
