"""The T4 comparison script, run on CPU with stand-in graphs."""

import torch
from conftest import VOCAB
from test_forward import ReplayByRerunning, SegmentsByRerunning

from engine.forward import LeanForward
from experiments import fast_forward


def test_comparison_and_timings_run_and_find_no_difference(context, monkeypatch):
    monkeypatch.setattr(ReplayByRerunning, "_free_mib", staticmethod(lambda: 1e6))
    monkeypatch.setattr(fast_forward, "used_mib", lambda: 0.0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    lean = LeanForward(context.target)
    forwards = {"lean": lean, "segmented": SegmentsByRerunning(lean), "full": ReplayByRerunning(lean)}
    assert fast_forward.record(forwards["full"])["graphs"] == 6 + 831
    fast_forward.record(forwards["segmented"])

    prompts = [{"ids": [i % VOCAB for i in range(n)]} for n in (1, 128, 300, 768)]
    for result in fast_forward.compare(context.target, "cpu", forwards, prompts).values():
        assert result["identical"] == result["steps"] == 4 * fast_forward.OUTPUT_TOKENS
        assert result["identical_caches"] == result["caches"] == 4
        assert result["first_difference"] is None

    rows = fast_forward.timings(context.target, "cpu", forwards, repeats=2)
    assert all(set(row) == {"reference", *forwards} for row in rows.values())


def test_a_changed_logit_is_reported():
    comparison = fast_forward.Comparison()
    comparison.add_logits({"cached": 5}, torch.tensor([1.0, 2.0]), torch.tensor([2.5, 2.0]))
    assert (comparison.identical, comparison.steps, comparison.token_errors) == (0, 1, 1)
    assert comparison.first_difference == {"cached": 5, "largest_difference": 1.5}
