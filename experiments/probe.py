"""Measure forward costs on the T4 and test which speedups keep output exact.

Run from the repository root: python -m experiments.probe
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from transformers import DynamicCache, StaticCache

from engine.executor import CHUNK_TOKENS, Executor, lowest_argmax
from engine.state import RequestState

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_TOKENS = 24
MAX_PROMPT = 768
VERIFY_TOKENS = 4


# --- Cache helpers -----------------------------------------------------------


def copy_cache(cache: DynamicCache, length: int | None = None) -> DynamicCache:
    """Independent copy of the first `length` cached tokens (default: all)."""
    copy = DynamicCache()
    for index, layer in enumerate(cache.layers):
        copy.update(
            layer.keys[:, :, :length].clone(), layer.values[:, :, :length].clone(), index
        )
    return copy


def merge_caches(caches: list[DynamicCache]) -> tuple[DynamicCache, torch.Tensor]:
    """Stack single-request caches into one left-padded batch, plus its mask."""
    lengths = [cache.get_seq_length() for cache in caches]
    longest = max(lengths)

    def stack(tensors):
        return torch.cat(
            [torch.nn.functional.pad(t, (0, 0, longest - t.shape[2], 0)) for t in tensors]
        )

    merged = DynamicCache()
    for index in range(len(caches[0].layers)):
        merged.update(
            stack([c.layers[index].keys for c in caches]),
            stack([c.layers[index].values for c in caches]),
            index,
        )
    mask = torch.zeros(len(caches), longest, dtype=torch.long, device=merged.layers[0].keys.device)
    for row, length in enumerate(lengths):
        mask[row, longest - length :] = 1
    return merged, mask


# --- Generation techniques ---------------------------------------------------


def prefill(executor: Executor, prompt: list[int], cache=None) -> tuple[RequestState, torch.Tensor]:
    """Prefill in oracle-sized chunks; return the state and final logits."""
    state = RequestState("probe", 0, prompt, OUTPUT_TOKENS)
    if cache is not None:
        state.cache = cache
    logits = None
    while state.in_prefill:
        logits = executor.prefill_chunk(state)
    return state, logits


def finish(executor: Executor, state: RequestState, logits: torch.Tensor) -> tuple[list[int], list[float]]:
    """Decode one token at a time; return tokens and top-two logit gaps."""
    gaps = []
    while True:
        first, second = torch.topk(logits.float(), 2).values.tolist()
        gaps.append(first - second)
        state.committed.append(lowest_argmax(logits))
        if state.done:
            return state.committed, gaps
        logits = executor.decode(state)


def batched_decode(target, device, caches, first_tokens) -> list[list[int]]:
    """Decode several requests together, one row each."""
    cache, mask = merge_caches(caches)
    outputs = [[token] for token in first_tokens]
    positions = mask.sum(dim=1, keepdim=True)
    while len(outputs[0]) < OUTPUT_TOKENS:
        mask = torch.cat([mask, mask.new_ones(len(outputs), 1)], dim=1)
        with torch.inference_mode():
            logits = target(
                input_ids=torch.tensor([[row[-1]] for row in outputs], device=device),
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[:, -1]
        for row, output in enumerate(outputs):
            output.append(lowest_argmax(logits[row]))
        positions = positions + 1
    return outputs


def multi_token_verify(target, device, cache, expected: list[int]) -> list[int]:
    """Feed oracle tokens several at a time, as a perfect draft would."""
    tokens = [expected[0]]
    for start in range(0, len(expected) - 1, VERIFY_TOKENS):
        draft = expected[start : min(start + VERIFY_TOKENS, len(expected) - 1)]
        with torch.inference_mode():
            logits = target(
                input_ids=torch.tensor([draft], device=device),
                past_key_values=cache,
                use_cache=True,
            ).logits[0]
        tokens += [lowest_argmax(row) for row in logits]
    return tokens


# --- Exactness probe ---------------------------------------------------------


class Tally:
    """Counts exact requests for one technique and keeps every first mismatch."""

    def __init__(self):
        self.requests = 0
        self.mismatches = []

    def add(self, prompt: dict, expected: list[int], actual: list[int], gaps: list[float]) -> None:
        self.requests += 1
        for position, (want, got) in enumerate(zip(expected, actual, strict=True)):
            if want != got:
                self.mismatches.append(
                    {
                        "prompt": prompt["index"],
                        "kind": prompt["kind"],
                        "position": position,
                        "oracle_gap": gaps[position],
                    }
                )
                return

    def summary(self) -> dict:
        exact = self.requests - len(self.mismatches)
        return {"requests": self.requests, "exact": exact, "mismatches": self.mismatches}


def groups(items: list, sizes=(2, 3, 4, 5, 6, 7, 8)) -> Iterator[list]:
    """Split items into consecutive groups, cycling through batch sizes."""
    start = turn = 0
    while start < len(items):
        size = sizes[turn % len(sizes)]
        yield items[start : start + size]
        start, turn = start + size, turn + 1


def probe_exactness(target, device: str, prompts: list[dict]) -> dict:
    executor = Executor(target, device)
    names = ("batched_decode", "prefix_reuse", "whole_prompt_prefill", "static_cache", "multi_token_verify")
    tallies = {name: Tally() for name in names}
    prefix_bitwise = {"checked": 0, "identical_logits": 0}
    all_gaps, seen, started = [], 0, time.perf_counter()

    for group in groups(prompts):
        caches, expected_group, gaps_group = [], [], []
        for prompt in group:
            ids = prompt["ids"]
            state, logits = prefill(executor, ids)
            prefilled = copy_cache(state.cache)
            expected, gaps = finish(executor, state, logits)
            all_gaps += gaps
            caches.append(prefilled)
            expected_group.append(expected)
            gaps_group.append(gaps)

            # Resume from the last chunk boundary, as a prefix-cache hit would.
            boundary = (len(ids) - 1) // CHUNK_TOKENS * CHUNK_TOKENS
            if boundary:
                resumed = RequestState("probe", 0, ids, OUTPUT_TOKENS, prefilled=boundary)
                resumed.cache = copy_cache(prefilled, boundary)
                resumed_logits = executor.prefill_chunk(resumed)
                prefix_bitwise["checked"] += 1
                prefix_bitwise["identical_logits"] += torch.equal(resumed_logits, logits)
                tallies["prefix_reuse"].add(
                    prompt, expected, finish(executor, resumed, resumed_logits)[0], gaps
                )

            if boundary:  # a single-chunk prompt is already prefilled whole
                whole = RequestState("probe", 0, ids, OUTPUT_TOKENS, prefilled=len(ids))
                whole_logits = executor._forward(whole, ids)
                tallies["whole_prompt_prefill"].add(
                    prompt, expected, finish(executor, whole, whole_logits)[0], gaps
                )

            static = StaticCache(config=target.config, max_cache_len=MAX_PROMPT + OUTPUT_TOKENS)
            tallies["static_cache"].add(
                prompt, expected, finish(executor, *prefill(executor, ids, static))[0], gaps
            )

            verified = multi_token_verify(target, device, copy_cache(prefilled), expected)
            tallies["multi_token_verify"].add(prompt, expected, verified, gaps)

        batched = batched_decode(target, device, caches, [e[0] for e in expected_group])
        for prompt, expected, actual, gaps in zip(group, expected_group, batched, gaps_group):
            tallies["batched_decode"].add(prompt, expected, actual, gaps)

        seen += len(group)
        wrong = {name: len(tally.mismatches) for name, tally in tallies.items()}
        elapsed = (time.perf_counter() - started) / 60
        print(f"{seen}/{len(prompts)} prompts, {elapsed:.1f} min, mismatches {wrong}", flush=True)

    return {
        "output_tokens": OUTPUT_TOKENS,
        "techniques": {name: tally.summary() for name, tally in tallies.items()},
        "prefix_reuse_bitwise": prefix_bitwise,
        "oracle_gaps": {
            "positions": len(all_gaps),
            "exact_ties": sum(gap == 0 for gap in all_gaps),
            "at_or_below": {
                str(limit): sum(gap <= limit for gap in all_gaps)
                for limit in (0.0156, 0.0313, 0.0625, 0.125, 0.25, 0.5)
            },
        },
    }


# --- Prompts -----------------------------------------------------------------


def build_prompts(tokenizer, count: int, seed: int) -> list[dict]:
    """Half English prose, a quarter practice-style records, a quarter random IDs."""
    from pydoc_data.topics import topics  # English documentation shipped with Python

    rng = random.Random(seed)
    prose = tokenizer.encode("\n".join(topics.values()), add_special_tokens=False)
    workloads = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
    prompts = []
    for index in range(count):
        length = rng.randint(1, MAX_PROMPT)
        kind = ("prose", "records", "prose", "random")[index % 4]
        if kind == "prose":
            start = rng.randrange(len(prose) - length)
            ids = prose[start : start + length]
        elif kind == "records":
            records = rng.sample(workloads["records"], len(workloads["records"]))
            text = workloads["common"] + "\n".join(records) + "\nNext entry:"
            encoded = tokenizer.encode(text, add_special_tokens=False)
            ids = (encoded * (length // len(encoded) + 1))[:length]
        else:
            ids = [rng.randrange(tokenizer.vocab_size) for _ in range(length)]
        prompts.append({"index": index, "kind": kind, "ids": ids})
    return prompts


# --- Timing ------------------------------------------------------------------


def time_forward(target, cache, repeats: int = 15, **inputs) -> dict:
    """Median milliseconds until the call returns, and until the GPU finishes.

    If the two are close, Python and kernel launches limit speed, not the GPU.
    """
    launch, total = [], []
    added = inputs["input_ids"].shape[1]
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            target(past_key_values=cache, use_cache=True, logits_to_keep=1, **inputs)
        launched = time.perf_counter()
        torch.cuda.synchronize()
        total.append((time.perf_counter() - start) * 1000)
        launch.append((launched - start) * 1000)
        cache.crop(-added)
    # The first few calls include allocator and kernel warmup.
    return {
        "launch_ms": round(statistics.median(launch[3:]), 2),
        "total_ms": round(statistics.median(total[3:]), 2),
    }


def profile(target, device: str, cached: int = 512) -> dict:
    """Cost of one forward by chunk size and by decode batch size."""
    state, _ = prefill(Executor(target, device), [17] * cached)
    result = {"cached_tokens": cached, "one_request_by_tokens": {}, "decode_by_batch": {}}
    for tokens in (1, 4, 16, 32, 64, 128, 256):
        ids = torch.full((1, tokens), 17, device=device)
        timing = time_forward(target, copy_cache(state.cache), input_ids=ids)
        result["one_request_by_tokens"][tokens] = timing
    for batch in (1, 2, 4, 8):
        cache, mask = merge_caches([state.cache] * batch)
        timing = time_forward(
            target,
            cache,
            input_ids=torch.full((batch, 1), 17, device=device),
            attention_mask=torch.cat([mask, mask.new_ones(batch, 1)], dim=1),
            position_ids=torch.full((batch, 1), cached, device=device),
        )
        result["decode_by_batch"][batch] = timing
    return result


def main() -> None:
    from transformers import AutoTokenizer

    from benchmark.prepare_inputs import TARGET, TARGET_REVISION
    from run_practice import load_context, require_t4

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "probe.json")
    args = parser.parse_args()

    result = {"gpu": require_t4(), "torch": torch.__version__, "seed": args.seed}
    context = load_context()

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    result["profile"] = profile(context.target, context.device)
    save()  # keep the timings even if the longer probe is interrupted
    print(json.dumps(result["profile"], indent=2), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    prompts = build_prompts(tokenizer, args.prompts, args.seed)
    result["exactness"] = probe_exactness(context.target, context.device, prompts)
    save()
    for name, tally in result["exactness"]["techniques"].items():
        print(f"{name}: {tally['exact']}/{tally['requests']} exact")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
