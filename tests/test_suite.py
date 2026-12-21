"""The score estimator, with a tiny CPU model in place of the T4."""

import torch
from conftest import VOCAB

import submission
from experiments import suite
from practice.workloads import burst, random_ids


def test_a_trace_is_scored_like_the_judge(context, monkeypatch):
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    config = submission.OPTIMIZED
    monkeypatch.setattr(submission, "OPTIMIZED", type(config)(use_graphs=False))
    fixture = [dict(r, arrival_ms=0) for r in burst(3, random_ids(VOCAB))]
    result = suite.run_trace(context, "burst", fixture, trials=1)
    assert result["mismatches"] == [] and result["correctness_points"] == 30
    assert 0 <= result["latency_points"] <= 20
    assert len(result["baseline"]) == len(result["optimized"]) == 1
