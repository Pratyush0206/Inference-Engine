"""Random workloads stay inside the official bounds, and the simulator runs."""

import pytest

from engine.optimized import OPTIMIZED
from experiments.simulate import CONTENT, score, simulate
from practice.workloads import FAMILIES


@pytest.mark.parametrize("family", FAMILIES)
def test_workloads_respect_the_official_bounds(family):
    make = FAMILIES[family]
    for seed in range(200):
        fixture = make(seed, CONTENT)
        steady = [r for r in fixture if r["steady"]]
        assert (5 if family == "pressure" else 1) <= len(fixture) <= 24
        assert len(steady) == (4 if family == "pressure" else 0)
        assert all(r["arrival_ms"] == 0 and r["output_tokens"] >= 12 for r in steady)
        assert min(r["arrival_ms"] for r in fixture if not r["steady"]) == 0
        for r in fixture:
            assert 1 <= len(r["prompt_ids"]) <= 768
            assert 1 <= r["output_tokens"] <= 64
            assert 0 <= r["arrival_ms"] <= 5000
        assert len({r["request_id"] for r in fixture}) == len(fixture)
        assert fixture == make(seed, CONTENT)


def test_simulated_scores_beat_the_baseline_without_breaking_guards():
    suite = {
        family: [(f, simulate(f, None)) for f in (make(s, CONTENT) for s in range(20))]
        for family, make in FAMILIES.items()
    }
    result = score(suite, OPTIMIZED)
    assert result["burst"] > 15 and result["pressure"] > 15
    assert result["burst_zeros"] == result["pressure_zeros"] == 0
