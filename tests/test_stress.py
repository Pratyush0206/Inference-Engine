"""Edge-case workloads: valid, exact on CPU, and safe in simulated time."""

import json

import pytest
from conftest import VOCAB
from test_t4_scripts import TinyTokenizer, fake_t4  # noqa: F401 (fixture)

from engine.optimized import OPTIMIZED
from experiments import stress
from experiments.simulate import CONTENT, simulate
from practice.driver import DEADLINE_MS
from practice.metrics import latency_points
from practice.stress import stress_cases
from practice.workloads import random_ids

CASES = stress_cases(CONTENT, CONTENT, [[1, 2, 3]] * 8)


@pytest.mark.parametrize("name", CASES)
def test_cases_are_valid_and_safe_in_simulation(name):
    fixture = CASES[name]
    pressure = name.startswith("pressure")
    steady = [r for r in fixture if r["steady"]]
    assert (5 if pressure else 1) <= len(fixture) <= 24
    assert len(steady) == (4 if pressure else 0)
    assert all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady)
    assert min(r["arrival_ms"] for r in fixture) == 0
    assert len({r["request_id"] for r in fixture}) == len(fixture)
    for r in fixture:
        assert 1 <= len(r["prompt_ids"]) <= 768
        assert 1 <= r["output_tokens"] <= 64
        assert 0 <= r["arrival_ms"] <= 5000
    baseline, ours = simulate(fixture, None), simulate(fixture, OPTIMIZED)
    assert ours["makespan_ms"] < DEADLINE_MS
    assert latency_points([baseline], [ours], pressure) > 0


def test_stress_main(fake_t4, context, monkeypatch, tmp_path):  # noqa: F811
    out = tmp_path / "out.json"
    monkeypatch.setattr(stress, "require_t4", lambda: "fake T4")
    monkeypatch.setattr(stress, "load_context", lambda: context)
    monkeypatch.setattr(stress, "prose", lambda tokenizer: random_ids(VOCAB))
    argv = ["stress", "--trials", "1", "--random-traces", "1", "--out", str(out)]
    monkeypatch.setattr("sys.argv", argv)
    stress.main()
    cases = json.loads(out.read_text(encoding="utf-8"))["cases"]
    assert len(cases) == len(CASES) + 2
    for name, case in cases.items():
        assert case["optimized"]["mismatches"] == [], name
        assert case["optimized"]["error"] is None, name


def test_a_crash_is_reported_and_not_passed(context, monkeypatch):
    def crash(context, variant):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(stress, "build", crash)
    fixture = [dict(request_id="a", arrival_ms=0, prompt_ids=[1], output_tokens=1, steady=False)]
    case = stress.run_case(context, "burst: x", fixture, 1)
    assert not case["passed"]
    assert case["optimized"]["error"] == "RuntimeError: out of memory"
