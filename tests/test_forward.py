"""The lean and graph forwards must reproduce the reference bit for bit."""

import random
from types import SimpleNamespace

import pytest
import torch
from conftest import VOCAB

from engine.executor import CHUNK_TOKENS, Executor
from engine.forward import GraphForward, LeanForward, SegmentedForward
from engine.state import RequestState


class RerunOnReplay:
    """CPU stand-in for CUDA graphs: a replay runs the recorded body again.

    Like a real graph, it writes its results into the tensors returned at recording.
    """

    def _record(self, body):
        outputs = body()

        def replay():
            for kept, new in zip(outputs or (), body() or ()):
                kept.copy_(new)

        return SimpleNamespace(replay=replay), outputs


class ReplayByRerunning(RerunOnReplay, GraphForward):
    pass


class SegmentsByRerunning(RerunOnReplay, SegmentedForward):
    pass


@pytest.mark.parametrize("length", [1, 2, 127, 128, 129, 300, 768])
@pytest.mark.parametrize("kind", ["lean", "graph", "segmented"])
def test_logits_and_cache_are_bit_identical(context, length, kind):
    rng = random.Random(length)
    prompt = [rng.randrange(VOCAB) for _ in range(length)]
    lean = LeanForward(context.target)
    if kind == "lean":
        forward = lean
    elif kind == "graph":
        forward = ReplayByRerunning(lean)
    else:
        forward = SegmentsByRerunning(lean)
        forward.prepare_all()
    reference, state = Executor(context.target, "cpu"), RequestState("x", 0, prompt, 8)
    cache, start = lean.new_cache(), 0

    def check(token_ids, expected):
        nonlocal start
        if kind == "graph":
            forward.prepare(start, len(token_ids))
        actual = forward.run(token_ids, cache, start)
        start += len(token_ids)
        assert expected is None or torch.equal(actual, expected)

    while state.in_prefill:
        chunk = prompt[start : start + CHUNK_TOKENS]
        check(chunk, reference.prefill_chunk(state))
    for _ in range(8):
        token = rng.randrange(VOCAB)
        state.committed.append(token)
        check([token], reference.decode(state))

    for index, layer in enumerate(state.cache.layers):
        assert torch.equal(cache[index, 0, :, :start], layer.keys[0])
        assert torch.equal(cache[index, 1, :, :start], layer.values[0])


def test_graph_replays_keep_two_requests_separate(context):
    lean = LeanForward(context.target)
    graph = ReplayByRerunning(lean)
    prompts = {"a": [1, 2, 3], "b": [4, 5, 6]}
    caches = {name: lean.new_cache() for name in prompts}
    graph.prepare(0, 3)
    graph.prepare(3, 1)
    for name, prompt in prompts.items():
        graph.run(prompt, caches[name], 0)
    for name, prompt in prompts.items():
        alone = lean.new_cache()
        lean.run(prompt, alone, 0)
        assert torch.equal(graph.run([7], caches[name], 3), lean.run([7], alone, 3))
