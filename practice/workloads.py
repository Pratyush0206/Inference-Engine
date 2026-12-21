"""Random workloads within the official bounds, imitating the private suite."""

from __future__ import annotations

import random
from typing import Callable

MAX_PROMPT = 768

# Draws new prompt content: (rng, length) -> token IDs.
Content = Callable[[random.Random, int], list[int]]


def random_ids(vocab: int) -> Content:
    return lambda rng, length: [rng.randrange(vocab) for _ in range(length)]


def _length(rng: random.Random) -> int:
    """Mix chunk-aligned prompts, like the practice ones, with arbitrary lengths."""
    return rng.choice([128, 256, 512, 768]) if rng.random() < 0.4 else rng.randint(1, MAX_PROMPT)


def _prompt(rng: random.Random, length: int, earlier: list[list[int]], content: Content) -> list[int]:
    """New content, or a repeat, shared prefix or near match of an earlier prompt."""
    fresh = content(rng, length)
    if not earlier or rng.random() < 0.6:
        return fresh
    source = rng.choice(earlier)
    kind = rng.choice(["repeat", "shared prefix", "near match"])
    if kind == "repeat":
        return list(source)
    if kind == "near match":
        changed = list(source)
        changed[rng.randrange(len(changed))] = content(rng, 1)[0]
        return changed
    keep = rng.randint(1, min(length, len(source)))
    return source[:keep] + fresh[keep:]


def _offsets(rng: random.Random, count: int) -> list[int]:
    """Waves, a tight cluster or irregular arrivals; the first is at zero."""
    kind = rng.choice(["waves", "cluster", "irregular"])
    if kind == "waves":
        gap = rng.randint(20, 400)
        offsets = [gap * rng.randrange(5) for _ in range(count)]
    else:
        limit = 300 if kind == "cluster" else 5000
        offsets = [rng.randint(0, limit) for _ in range(count)]
    return sorted(offset - min(offsets) for offset in offsets)


def burst(seed: int, content: Content) -> list[dict]:
    rng = random.Random(f"burst-{seed}")
    count = rng.randint(1, 24)
    output = rng.randint(1, 64) if rng.random() < 0.5 else None  # shared or per request
    prompts, fixture = [], []
    for index, offset in enumerate(_offsets(rng, count)):
        prompts.append(_prompt(rng, _length(rng), prompts, content))
        fixture.append(
            dict(
                request_id=f"r{index}",
                arrival_ms=offset,
                prompt_ids=prompts[-1],
                output_tokens=output or rng.randint(1, 64),
                steady=False,
            )
        )
    return fixture


def pressure(seed: int, content: Content) -> list[dict]:
    rng = random.Random(f"pressure-{seed}")
    steady_output = rng.randint(12, 64)
    prompts, fixture = [], []
    for index in range(4):
        length = 128 if rng.random() < 0.5 else rng.randint(1, 256)
        prompts.append(_prompt(rng, length, prompts, content))
        fixture.append(
            dict(
                request_id=f"r{index}",
                arrival_ms=0,
                prompt_ids=prompts[-1],
                output_tokens=steady_output if rng.random() < 0.5 else rng.randint(12, 64),
                steady=True,
            )
        )
    for index, offset in enumerate(_offsets(rng, rng.randint(1, 20)), start=4):
        prompts.append(_prompt(rng, _length(rng), prompts, content))
        fixture.append(
            dict(
                request_id=f"r{index}",
                arrival_ms=offset,
                prompt_ids=prompts[-1],
                output_tokens=rng.randint(1, 64),
                steady=False,
            )
        )
    return fixture


FAMILIES = {"burst": burst, "pressure": pressure}
