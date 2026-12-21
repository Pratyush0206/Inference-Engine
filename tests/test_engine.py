"""Exactness: the canary example, and the baseline against the oracle."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import VOCAB

from engine.baseline import BaselineEngine
from engine.executor import lowest_argmax
from practice.driver import WARMUP, replay
from practice.oracle import first_mismatches, oracle_outputs, top_logits

ROOT = Path(__file__).resolve().parents[1]


def make_request(rng, name, prompt_length, output_tokens, arrival_ms=0, **extra):
    prompt = [rng.randrange(VOCAB) for _ in range(prompt_length)]
    return dict(
        request_id=name, arrival_ms=arrival_ms, prompt_ids=prompt, output_tokens=output_tokens, **extra
    )


def test_canary_order_ties_and_eos():
    canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    rows = iter(canary["next_token_logits"])
    fed = []

    def target(input_ids, **_):
        fed.append(input_ids[0].tolist())
        return SimpleNamespace(logits=torch.tensor([[next(rows)]], dtype=torch.float32))

    context = SimpleNamespace(target=target, device="cpu", eos_id=canary["eos_id"], max_active=8)
    trial = replay(BaselineEngine(context), [canary["request"]])
    assert trial.token_ids["adapter-canary"] == canary["expected_token_ids"]
    # Each committed token is fed back, and token 0 (EOS) does not stop the request.
    assert fed == [[1, 4], [5], [2], [0]]


def test_lowest_argmax_rejects_nan():
    with pytest.raises(FloatingPointError):
        lowest_argmax(torch.tensor([1.0, float("nan")]))


@pytest.mark.parametrize("seed", range(3))
def test_baseline_matches_oracle_on_mixed_requests(context, seed):
    rng = random.Random(seed)
    lengths = [1, 127, 128, 129, 256, 300, 768] + [rng.randint(1, 768) for _ in range(5)]
    fixture = [
        make_request(rng, f"r{i}", n, rng.choice([1, 2, 5, 12]), arrival_ms=rng.randint(0, 50))
        for i, n in enumerate(lengths)
    ]
    expected = oracle_outputs(context.target, "cpu", fixture)
    assert first_mismatches(expected, replay(BaselineEngine(context), fixture).token_ids) == []


def test_baseline_matches_oracle_with_pressure_trigger(context):
    rng = random.Random(7)
    fixture = [make_request(rng, f"s{i}", 128, 12, steady=True) for i in range(4)]
    fixture += [make_request(rng, f"p{i}", 400, 6, arrival_ms=5 * i) for i in range(6)]
    expected = oracle_outputs(context.target, "cpu", fixture)
    assert replay(BaselineEngine(context), fixture).token_ids == expected


def test_warmup_requests_run(context):
    trial = replay(BaselineEngine(context), WARMUP_IN_VOCAB)
    assert [len(tokens) for tokens in trial.token_ids.values()] == [3, 3]


WARMUP_IN_VOCAB = [dict(r, prompt_ids=[t % VOCAB for t in r["prompt_ids"]]) for r in WARMUP]


def test_baseline_step_order(context):
    """Decodes run in admission order, then one chunk of the oldest prefill."""
    rng = random.Random(1)
    engine = BaselineEngine(context)
    a, b = make_request(rng, "a", 128, 5), make_request(rng, "b", 200, 5)
    steps = []
    for arrivals in ([a, b], [], [], []):
        emitted = []
        engine.step(arrivals, lambda request_id, _: emitted.append(request_id))
        steps.append(emitted)
    # a prefills; a decodes while b needs two chunks; then both decode.
    assert steps == [["a"], ["a"], ["a", "b"], ["a", "b"]]


def test_mismatch_report_finds_wrong_token(context):
    request = make_request(random.Random(3), "x", 130, 6)
    expected = oracle_outputs(context.target, "cpu", [request])
    wrong = {"x": list(expected["x"])}
    wrong["x"][4] = (wrong["x"][4] + 1) % VOCAB
    (miss,) = first_mismatches(expected, wrong)
    assert (miss.position, miss.expected) == (4, expected["x"][4])
    assert top_logits(context.target, "cpu", request, 4)[0][0] == expected["x"][4]
    assert first_mismatches(expected, {"x": expected["x"][:5]})[0].actual is None
