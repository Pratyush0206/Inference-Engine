"""The score estimator, with a tiny CPU model in place of the T4."""

import torch
from conftest import VOCAB
from test_forward import SegmentsByRerunning

import submission
from experiments import suite
from practice.workloads import burst, random_ids


def test_a_trace_is_scored_like_the_judge(context, monkeypatch):
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(submission, "SegmentedForward", SegmentsByRerunning)
    submission._forwards.clear()
    fixture = [dict(r, arrival_ms=0) for r in burst(3, random_ids(VOCAB))]
    designs = ["none", "segmented"]
    result = suite.run_trace(context, "burst", fixture, 1, designs)
    submission._forwards.clear()
    assert result["mismatches"] == []
    assert result["correctness_points"] == {"none": 30, "segmented": 30}
    assert all(0 <= points <= 20 for points in result["latency_points"].values())
    assert list(result["summaries"]) == ["baseline", *designs]
