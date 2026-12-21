"""The probe's cache handling, checked where FP32 leaves no near ties to flip."""

import random

import pytest
import torch
from conftest import VOCAB

from experiments import probe


@pytest.fixture
def prompts():
    rng = random.Random(5)
    lengths = [1, 128, 129, 256, 300, 768, 40, 513, 200]
    return [
        {"index": i, "kind": "random", "ids": [rng.randrange(VOCAB) for _ in range(n)]}
        for i, n in enumerate(lengths)
    ]


def test_every_technique_reproduces_the_oracle_in_fp32(context, prompts):
    result = probe.probe_exactness(context.target, "cpu", prompts)
    for name, tally in result["techniques"].items():
        assert tally["mismatches"] == [], name
        assert tally["requests"] > 0
    assert result["techniques"]["batched_decode"]["requests"] == len(prompts)
    bitwise = result["prefix_reuse_bitwise"]
    assert bitwise["checked"] == bitwise["identical_logits"] == 6
    assert result["oracle_gaps"]["positions"] == len(prompts) * probe.OUTPUT_TOKENS


def test_tally_records_the_first_mismatch():
    tally = probe.Tally()
    tally.add({"index": 3, "kind": "prose"}, [1, 2, 3], [1, 9, 9], [0.5, 0.01, 0.4])
    assert tally.summary() == {
        "requests": 1,
        "exact": 0,
        "mismatches": [{"prompt": 3, "kind": "prose", "position": 1, "oracle_gap": 0.01}],
    }


def test_profile_runs(context, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    result = probe.profile(context.target, "cpu", cached=256)
    assert set(result["decode_by_batch"]) == {1, 2, 4, 8}
    assert all(t["total_ms"] > 0 for t in result["one_request_by_tokens"].values())


def test_prompts_cover_every_kind_within_bounds():
    class Tokenizer:
        vocab_size = 50

        def encode(self, text, add_special_tokens):
            return [ord(c) % 50 for c in text]

    built = probe.build_prompts(Tokenizer(), 40, seed=1)
    assert {p["kind"] for p in built} == {"prose", "records", "random"}
    assert all(1 <= len(p["ids"]) <= probe.MAX_PROMPT for p in built)
    assert built == probe.build_prompts(Tokenizer(), 40, seed=1)
