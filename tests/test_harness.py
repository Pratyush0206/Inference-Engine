"""Driver timing, contract checks and hand-computed metrics."""

import json
from pathlib import Path

import pytest

from practice.contract import ContractViolation
from practice.driver import ReplayTimeout, Trial, replay
from practice.metrics import latency_points, nearest_rank_p95, summarize

ROOT = Path(__file__).resolve().parents[1]


def request(name, arrival_ms=0, output_tokens=3, **extra):
    return dict(
        request_id=name, arrival_ms=arrival_ms, prompt_ids=[1], output_tokens=output_tokens, **extra
    )


class ScriptedEngine:
    """Emits one token per live request per step; every token takes 10 ms."""

    def __init__(self, clock, token_ms=10):
        self.clock, self.token_ms = clock, token_ms
        self.left, self.calls = {}, []

    def step(self, arrivals, emit):
        self.calls.append((self.clock.now(), [r["request_id"] for r in arrivals]))
        assert all("steady" not in r for r in arrivals)
        self.left.update({r["request_id"]: r["output_tokens"] for r in arrivals})
        for name in [n for n, left in self.left.items() if left]:
            self.clock.ms += self.token_ms
            self.left[name] -= 1
            emit(name, 5)


def test_arrivals_follow_time_then_fixture_order_and_idle_time_is_skipped(clock):
    fixture = [request("late", 500), request("a", 5), request("b", 0), request("c", 5)]
    engine = ScriptedEngine(clock)
    trial = replay(engine, fixture, clock)
    assert [names for _, names in engine.calls if names] == [["b"], ["a", "c"], ["late"]]
    assert engine.calls[-3][0] == 500  # jumped straight to the next release
    assert trial.commit_ms["b"][0] == 10
    assert trial.scheduled_arrival_ms["late"] == 500


def test_pressure_requests_are_scheduled_from_the_fourth_steady_token(clock):
    fixture = [request(f"s{i}", output_tokens=12, steady=True) for i in range(4)]
    fixture += [request("p0", 0), request("p1", 45)]
    trial = replay(ScriptedEngine(clock), fixture, clock)
    # Four streams at 10 ms per token: s0 commits its fourth token at 130 ms.
    assert trial.commit_ms["s0"][3] == 130
    assert trial.scheduled_arrival_ms["p0"] == 130
    assert trial.scheduled_arrival_ms["p1"] == 175


@pytest.mark.parametrize(
    "emits, message",
    [
        ([("a", 1)] * 9, "commits in one step"),
        ([("a", True)], "Python int"),
        ([("a", 1.0)], "Python int"),
        ([("ghost", 1)], "undelivered"),
        ([("one", 1)] * 2, "its budget"),
    ],
)
def test_contract_violations_fail_loudly(clock, emits, message):
    class Bad:
        def step(self, arrivals, emit):
            for name, token in emits:
                emit(name, token)

    fixture = [request("a", output_tokens=20), request("one", output_tokens=1)]
    with pytest.raises(ContractViolation, match=message):
        replay(Bad(), fixture, clock)


def test_more_than_eight_active_requests_fails(clock):
    with pytest.raises(ContractViolation, match="9 active"):
        replay(ScriptedEngine(clock), [request(f"r{i}") for i in range(9)], clock)


def test_stalled_engine_hits_the_deadline(clock):
    class Stalled:
        def step(self, arrivals, emit):
            clock.ms += 30_000

    with pytest.raises(ReplayTimeout):
        replay(Stalled(), [request("a")], clock)


def test_nearest_rank():
    assert nearest_rank_p95(list(range(1, 13))) == 12  # Burst practice: the maximum
    assert nearest_rank_p95([4, 1, 3, 2]) == 4
    assert nearest_rank_p95(list(range(1, 21))) == 19
    assert nearest_rank_p95(list(range(1, 25))) == 23


def test_summary_matches_hand_calculation():
    fixture = [request("s", steady=True), request("p")]
    trial = Trial(
        token_ids={"s": [1, 2, 3], "p": [9]},
        scheduled_arrival_ms={"s": 0, "p": 50},
        commit_ms={"s": [20, 30, 75], "p": [140]},
    )
    assert summarize(trial, fixture, {"s": [1, 2, 3], "p": [8]}) == {
        "exact_fraction": 0.5,
        "p95_ttft_ms": 90,
        "p95_worst_gap_ms": 45,
        "makespan_ms": 140,
    }


def summary(**changes):
    base = dict(exact_fraction=1.0, p95_ttft_ms=100, p95_worst_gap_ms=100, makespan_ms=1000)
    return [dict(base, **changes)] * 3


def test_latency_points_formula_and_guards():
    base = summary()
    assert latency_points(base, base, pressure=False) == 10
    assert latency_points(base, summary(p95_ttft_ms=50), pressure=False) == 20
    assert latency_points(base, summary(p95_ttft_ms=10), pressure=False) == 20
    assert latency_points(base, summary(p95_ttft_ms=50, makespan_ms=1251), pressure=False) == 0
    assert latency_points(base, summary(p95_ttft_ms=50, exact_fraction=0.9), pressure=False) == 0
    assert latency_points(base, summary(p95_worst_gap_ms=50), pressure=True) == 20
    assert latency_points(base, summary(p95_worst_gap_ms=50, p95_ttft_ms=126), pressure=True) == 0


def test_public_inputs_match_the_brief():
    data = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    assert [len(r["prompt_ids"]) for r in data["burst"]] == [
        128, 512, 512, 256, 128, 512, 256, 512, 128, 256, 512, 128
    ]  # fmt: skip
    assert sum(r["steady"] for r in data["pressure"]) == 4
    assert [r["arrival_ms"] for r in data["pressure"][4:]] == [0, 0, 40, 40, 100, 100, 160, 160]
