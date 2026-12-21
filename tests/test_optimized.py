"""The optimized engine: exact output, scheduling rules, prefix reuse, fallbacks."""

import dataclasses
import random

import pytest
import torch
from conftest import VOCAB
from test_forward import ReplayByRerunning

import submission
from engine.forward import LeanForward
from engine.optimized import ABLATION, OPTIMIZED, OptimizedEngine
from engine.prefix import PrefixCache
from engine.scheduler import Scheduler
from engine.state import RequestState
from practice.driver import WARMUP, replay
from practice.oracle import oracle_outputs
from practice.workloads import FAMILIES, random_ids

CONTENT = random_ids(VOCAB)


@pytest.fixture
def adapter(context, monkeypatch):
    """submission.make_engine with stand-in graphs and plenty of memory."""
    monkeypatch.setattr(submission, "GraphForward", ReplayByRerunning)
    monkeypatch.setattr(ReplayByRerunning, "_free_mib", staticmethod(lambda: 1e6))
    submission._forwards.clear()
    yield lambda variant: submission.make_engine(context, variant)
    submission._forwards.clear()


def quick(fixture):
    """Compress release times so real-time replays stay short."""
    return [dict(r, arrival_ms=r["arrival_ms"] // 50) for r in fixture]


@pytest.mark.parametrize("variant", ["optimized", "ablation"])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", range(4))
def test_random_workloads_match_the_oracle(context, adapter, variant, family, seed):
    fixture = quick(FAMILIES[family](seed, CONTENT))
    expected = oracle_outputs(context.target, "cpu", fixture)
    assert replay(adapter(variant), fixture).token_ids == expected


def test_extreme_requests_match_the_oracle(context, adapter):
    rng = random.Random(0)
    shapes = [(1, 1), (1, 64), (768, 1), (768, 64), (127, 2), (128, 1), (129, 64), (640, 64)] * 3
    fixture = [
        dict(request_id=f"r{i}", arrival_ms=0, prompt_ids=CONTENT(rng, n), output_tokens=out)
        for i, (n, out) in enumerate(shapes)
    ]
    expected = oracle_outputs(context.target, "cpu", fixture)
    assert replay(adapter("optimized"), fixture).token_ids == expected


def test_repeated_prompts_skip_prefill_and_stay_exact(context, adapter):
    prompt = CONTENT(random.Random(1), 300)
    near = prompt[:299] + [(prompt[299] + 1) % VOCAB]
    prompts = {"first": prompt, "repeat": prompt, "near": near, "longer": prompt + prompt[:100]}
    fixture = [
        dict(request_id=name, arrival_ms=0, prompt_ids=ids, output_tokens=5)
        for name, ids in prompts.items()
    ]
    engine = adapter("optimized")
    assert replay(engine, fixture).token_ids == oracle_outputs(context.target, "cpu", fixture)
    reused = {name: 0 for name in prompts}
    for record in engine.trace:
        reused[record["request_id"]] += record.get("reused_tokens", 0)
    # 300 is not a chunk boundary for the longer prompt, so it reuses only 256.
    assert reused == {"first": 0, "repeat": 300, "near": 256, "longer": 256}


def test_prefill_cost_includes_the_gpus_work(context):
    """A chunk whose logits nobody reads must still be waited for."""
    calls = []

    class Recorded(LeanForward):
        def run(self, tokens, cache, start):
            calls.append(len(tokens))
            return super().run(tokens, cache, start)

        def wait(self):
            calls.append("wait")

    fixture = [dict(request_id="a", arrival_ms=0, prompt_ids=[1] * 300, output_tokens=1)]
    replay(OptimizedEngine(Recorded(context.target), 8, ABLATION), fixture)
    assert calls == [128, "wait", 128, "wait", 44]


def test_engines_share_no_prompt_state(adapter):
    fixture = [dict(request_id="a", arrival_ms=0, prompt_ids=[1] * 200, output_tokens=2)]
    first, second = adapter("optimized"), adapter("optimized")
    replay(first, fixture)
    replay(second, fixture)
    assert all(not record.get("reused_tokens") for record in second.trace)
    assert first.forward is second.forward  # only the recorded graphs persist


def test_missing_graphs_fall_back_to_the_lean_forward(context):
    class HalfOfMemory(ReplayByRerunning):
        def _free_mib(self):
            return 1e6 if len(self.graphs) < 400 else 0

    forward = HalfOfMemory(LeanForward(context.target))
    forward.prepare_all()
    assert len(forward.graphs) == 400
    decode_lengths = sorted(start for start, count in forward.graphs if count == 1)
    assert decode_lengths[0] <= 8 and decode_lengths[-1] >= 824  # spread, not truncated
    fixture = quick(FAMILIES["burst"](2, CONTENT))
    engine = OptimizedEngine(forward, 8, OPTIMIZED)
    assert replay(engine, fixture).token_ids == oracle_outputs(context.target, "cpu", fixture)


def test_warmup_leaves_no_trace_of_its_prompts(adapter):
    warmup = [dict(r, prompt_ids=[t % VOCAB for t in r["prompt_ids"]]) for r in WARMUP]
    trial = replay(adapter("optimized"), warmup)
    assert [len(tokens) for tokens in trial.token_ids.values()] == [3, 3]
    fresh = adapter("optimized")
    assert fresh.prefixes.entries == {} and not fresh.queue and not fresh.active


def test_ablation_changes_exactly_one_setting():
    optimized, ablation = dataclasses.asdict(OPTIMIZED), dataclasses.asdict(ABLATION)
    assert [k for k in optimized if optimized[k] != ablation[k]] == ["graphs"]


# --- Scheduler rules ---------------------------------------------------------


def stream(name, last_commit_ms, remaining=10):
    state = RequestState(name, 0, [1], remaining + 1, prefilled=1, committed=[5])
    state.last_commit_ms = last_commit_ms
    return state


def newcomer(name="new"):
    return RequestState(name, 0, [1] * 300, 5)


@pytest.fixture
def scheduler():
    return Scheduler(gap_target_ms=100, max_streams=5)  # 30 ms chunks, 20 ms decodes


def pick(scheduler, now, active, queued=0):
    decision = scheduler.choose(now, active, queued)
    return decision.action, decision.state.request_id


def test_prefill_runs_when_no_stream_is_waiting(scheduler):
    assert pick(scheduler, 0, [newcomer("a"), newcomer("b")]) == ("prefill", "a")


def test_prefill_uses_slack_but_not_at_a_streams_expense(scheduler):
    scheduler.last_prefill_ms = 5
    active = [stream("s", 0), stream("t", 10), newcomer()]
    assert pick(scheduler, 30, active) == ("prefill", "new")  # done at 60, 80, 100
    assert pick(scheduler, 55, active) == ("decode", "s")


def test_newcomers_progress_even_without_slack(scheduler):
    active = [stream(f"s{i}", 10 * i) for i in range(4)] + [newcomer()]
    scheduler.last_prefill_ms = 5
    assert pick(scheduler, 90, active) == ("decode", "s0")
    scheduler.last_prefill_ms = -1  # every stream has advanced since the last chunk
    assert pick(scheduler, 90, active) == ("prefill", "new")


def test_with_a_queue_enough_streams_pause_prefill_and_the_shortest_finishes(scheduler):
    active = [stream(f"s{i}", 0, remaining=10 - i) for i in range(5)] + [newcomer()]
    assert pick(scheduler, 0, active) == ("prefill", "new")
    assert pick(scheduler, 0, active, queued=1) == ("decode", "s4")
    assert pick(scheduler, 90, active, queued=1) == ("decode", "s0")


# --- Prefix cache ------------------------------------------------------------


def test_prefix_boundaries_and_full_match_rule():
    assert PrefixCache.boundaries(300) == [128, 256, 300]
    assert PrefixCache.boundaries(256) == [128, 256]
    assert PrefixCache.boundaries(5) == [5]

    prefixes = PrefixCache()
    longer = RequestState("a", 0, [7] * 300, 1, prefilled=128, cache=torch.zeros(1))
    prefixes.store(longer)
    exact = RequestState("b", 0, [7] * 128, 1)
    assert prefixes.longest_match(exact) is None  # no first token known for this prompt
    assert prefixes.longest_match(RequestState("c", 0, [7] * 129, 1))[0] == 128
    exact.prefilled = 128
    prefixes.store(exact)
    prefixes.store_first_token(exact, 42)
    assert prefixes.longest_match(RequestState("d", 0, [7] * 128, 1))[1].first_token == 42
