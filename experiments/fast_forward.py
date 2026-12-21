"""Check on the T4 that the fast forwards are bit-identical, and time them.

Run from the repository root: python -m experiments.fast_forward
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from engine.executor import CHUNK_TOKENS, Executor, lowest_argmax
from engine.forward import MAX_CACHED, GraphForward, LeanForward
from engine.state import RequestState
from experiments.probe import MAX_PROMPT, OUTPUT_TOKENS, build_prompts

ROOT = Path(__file__).resolve().parents[1]
EDGE_LENGTHS = (1, 2, 127, 128, 129, 256, 257, 640, 767, 768)


class Comparison:
    """Counts steps whose logits match the reference exactly, and wrong tokens."""

    def __init__(self):
        self.steps = self.identical = self.token_errors = 0
        self.caches = self.identical_caches = 0
        self.first_difference = None

    def add_logits(self, where: dict, expected: torch.Tensor, actual: torch.Tensor) -> None:
        self.steps += 1
        if torch.equal(expected, actual):
            self.identical += 1
            return
        self.token_errors += lowest_argmax(expected) != lowest_argmax(actual)
        if self.first_difference is None:
            largest = (expected.float() - actual.float()).abs().max().item()
            self.first_difference = {**where, "largest_difference": largest}

    def add_cache(self, reference, cache: torch.Tensor, length: int) -> None:
        self.caches += 1
        self.identical_caches += all(
            torch.equal(cache[i, 0, :, :length], layer.keys[0])
            and torch.equal(cache[i, 1, :, :length], layer.values[0])
            for i, layer in enumerate(reference.layers)
        )


def compare(target, device: str, forwards: dict, prompts: list[dict]) -> dict:
    """Run every forward beside the reference, feeding it the reference's tokens."""
    reference = Executor(target, device)
    results = {name: Comparison() for name in forwards}
    for done, prompt in enumerate(prompts, start=1):
        ids = prompt["ids"]
        state = RequestState("compare", 0, ids, OUTPUT_TOKENS)
        caches = {name: f.new_cache() for name, f in forwards.items()}
        start = 0

        def check(tokens, expected):
            for name, forward in forwards.items():
                actual = forward.run(tokens, caches[name], start)
                if expected is not None:
                    where = {"prompt_tokens": len(ids), "cached": start, "count": len(tokens)}
                    results[name].add_logits(where, expected, actual)

        while state.in_prefill:
            chunk = ids[start : start + CHUNK_TOKENS]
            expected = reference.prefill_chunk(state)
            check(chunk, expected)
            start += len(chunk)
        while True:
            state.committed.append(lowest_argmax(expected))
            if state.done:
                break
            expected = reference.decode(state)
            check([state.committed[-1]], expected)
            start += 1
        for name, cache in caches.items():
            results[name].add_cache(state.cache, cache, start)
        if done % 10 == 0:
            same = {name: f"{r.identical}/{r.steps}" for name, r in results.items()}
            print(f"{done}/{len(prompts)} prompts, identical steps {same}", flush=True)
    return {name: vars(result) for name, result in results.items()}


class GraphWithLeanFallback:
    """Graphs for decodes and full chunks; the lean forward for odd-sized chunks."""

    def __init__(self, lean: LeanForward, graph: GraphForward):
        self.lean, self.graph = lean, graph
        self.new_cache = lean.new_cache

    def run(self, tokens: list[int], cache: torch.Tensor, start: int) -> torch.Tensor:
        ready = (start, len(tokens)) in self.graph.graphs
        return (self.graph if ready else self.lean).run(tokens, cache, start)


def used_mib() -> float:
    """Whole-GPU usage; graph storage is not visible to PyTorch's allocator."""
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def record_graphs(lean: LeanForward) -> tuple[GraphForward, dict]:
    """Record every full prefill chunk and every decode length, measuring the cost."""
    warm = lean.new_cache()
    for start, count in ((0, CHUNK_TOKENS), (CHUNK_TOKENS, CHUNK_TOKENS), (256, 1)):
        lean.run([17] * count, warm, start)  # load kernels before recording
    graph = GraphForward(lean)
    shapes = [(start, CHUNK_TOKENS) for start in range(0, MAX_PROMPT, CHUNK_TOKENS)]
    shapes += [(cached, 1) for cached in range(1, MAX_CACHED)]
    memory, started, error = used_mib(), time.perf_counter(), None
    for index, shape in enumerate(shapes, start=1):
        try:
            graph.prepare(*shape)
        except RuntimeError as failure:  # includes out-of-memory
            error = f"{type(failure).__name__} at {shape}: {str(failure)[:300]}"
            break
        if index % 100 == 0:
            print(f"recorded {index}/{len(shapes)}, {used_mib() - memory:.0f} MiB", flush=True)
    cost = {
        "recorded": len(graph.graphs),
        "requested": len(shapes),
        "seconds": round(time.perf_counter() - started, 1),
        "mib": round(used_mib() - memory),
        "error": error,
    }
    return graph, cost


def measure(call, repeats: int, reset=lambda: None) -> dict:
    """Milliseconds from the call until its token is ready on the host."""
    times = []
    for _ in range(repeats + 3):
        start = time.perf_counter()
        lowest_argmax(call())
        times.append((time.perf_counter() - start) * 1000)
        reset()
    times = sorted(times[3:])  # the first calls include warmup
    return {
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(times[int(0.95 * (len(times) - 1))], 2),
    }


def timings(target, device: str, forwards: dict, repeats: int = 30) -> dict:
    """Host-ready latency of the same step through each forward."""
    reference = Executor(target, device)
    result = {}
    for cached, count in ((128, 1), (512, 1), (800, 1), (0, 128), (128, 128), (640, 128)):
        tokens = [17] * count
        state = RequestState("time", 0, [17] * cached, OUTPUT_TOKENS, cache=DynamicCache())
        while state.in_prefill:
            reference.prefill_chunk(state)
        caches = {name: forward.new_cache() for name, forward in forwards.items()}
        for cache in caches.values():
            for index, layer in enumerate(state.cache.layers):
                cache[index, 0, :, :cached] = layer.keys[0]
                cache[index, 1, :, :cached] = layer.values[0]

        def drop_new_tokens():
            if cached:
                state.cache.crop(-count)
            else:
                state.cache = DynamicCache()

        row = {"reference": measure(lambda: reference._forward(state, tokens), repeats, drop_new_tokens)}
        for name, forward in forwards.items():
            row[name] = measure(lambda: forward.run(tokens, caches[name], cached), repeats)
        result[f"{count} tokens after {cached}"] = row
        print(f"{count} tokens after {cached}: {row}", flush=True)
    return result


def main() -> None:
    from transformers import AutoTokenizer

    from benchmark.prepare_inputs import TARGET, TARGET_REVISION
    from run_practice import load_context, require_t4

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=int, default=60)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "fast_forward.json")
    args = parser.parse_args()

    result = {"gpu": require_t4(), "torch": torch.__version__}
    context = load_context()

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lean = LeanForward(context.target)
    graph, result["graph_recording"] = record_graphs(lean)
    print(result["graph_recording"], flush=True)
    forwards = {"lean": lean, "graph": GraphWithLeanFallback(lean, graph)}
    save()

    result["timings"] = timings(context.target, context.device, forwards)
    save()

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    prompts = build_prompts(tokenizer, args.prompts, seed=1)
    rng = random.Random(2)
    for length in EDGE_LENGTHS:
        ids = [rng.randrange(tokenizer.vocab_size) for _ in range(length)]
        prompts.append({"index": len(prompts), "kind": "edge", "ids": ids})
    result["comparison"] = compare(context.target, context.device, forwards, prompts)
    save()
    print(json.dumps(result["comparison"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
