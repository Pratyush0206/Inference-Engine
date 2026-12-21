"""Scoring metrics from the published evaluation rules."""

from __future__ import annotations

from statistics import median

from practice.driver import Trial

GUARD_RATIO = 1.25


def nearest_rank_p95(values: list[float]) -> float:
    """Value at one-based index ceil(0.95 * n) of the sorted list."""
    ordered = sorted(values)
    # Integer arithmetic avoids floating-point error at exact multiples.
    return ordered[(95 * len(ordered) + 99) // 100 - 1]


def ttft_ms(trial: Trial) -> dict[str, float]:
    return {r: times[0] - trial.scheduled_arrival_ms[r] for r, times in trial.commit_ms.items()}


def worst_gap_ms(times: list[float]) -> float:
    """Largest gap between consecutive commits of one stream."""
    return max(later - earlier for earlier, later in zip(times, times[1:]))


def makespan_ms(trial: Trial) -> float:
    last_commit = max(times[-1] for times in trial.commit_ms.values())
    return last_commit - min(trial.scheduled_arrival_ms.values())


def exact_fraction(trial: Trial, expected: dict[str, list[int]]) -> float:
    return sum(trial.token_ids.get(r) == tokens for r, tokens in expected.items()) / len(expected)


def summarize(trial: Trial, fixture: list[dict], expected: dict[str, list[int]]) -> dict:
    steady = [r["request_id"] for r in fixture if r.get("steady")]
    return {
        "exact_fraction": exact_fraction(trial, expected),
        "p95_ttft_ms": nearest_rank_p95(list(ttft_ms(trial).values())),
        "p95_worst_gap_ms": (
            nearest_rank_p95([worst_gap_ms(trial.commit_ms[r]) for r in steady]) if steady else None
        ),
        "makespan_ms": makespan_ms(trial),
    }


def latency_points(baseline: list[dict], optimized: list[dict], pressure: bool) -> float:
    """One trace's normalized latency score, 0 to 20, from per-trial summaries."""

    def medians(name: str) -> tuple[float, float]:
        return median(s[name] for s in baseline), median(s[name] for s in optimized)

    if any(s["exact_fraction"] < 1 for s in optimized):
        return 0.0
    for name in ("makespan_ms", "p95_ttft_ms") if pressure else ("makespan_ms",):
        reference, ours = medians(name)
        if ours > GUARD_RATIO * reference:
            return 0.0
    reference, ours = medians("p95_worst_gap_ms" if pressure else "p95_ttft_ms")
    return 20 * min(1.0, reference / (2 * max(0.001, ours)))


def correctness_points(optimized: list[dict]) -> float:
    """One trace's share of exactness on the 30-point scale: worst trial counts."""
    return 30 * min(s["exact_fraction"] for s in optimized)
