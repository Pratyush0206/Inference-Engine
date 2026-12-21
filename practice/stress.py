"""Handmade workloads at the edges of the official bounds."""

from __future__ import annotations

import random

from practice.workloads import MAX_PROMPT, Content

CHUNK_EDGES = (1, 2, 127, 128, 129, 255, 256, 257, 383, 384, 385, 639, 640, 641, 767, 768)


def _requests(prompts: list[list[int]], outputs, offsets=0, steady: bool = False, first: int = 0):
    """One request per prompt; outputs and offsets may be shared or listed."""
    count = len(prompts)
    outputs = [outputs] * count if isinstance(outputs, int) else outputs
    offsets = [offsets] * count if isinstance(offsets, int) else offsets
    return [
        dict(
            request_id=f"r{index}",
            arrival_ms=offset,
            prompt_ids=list(prompt),
            output_tokens=output,
            steady=steady,
        )
        for index, (prompt, output, offset) in enumerate(
            zip(prompts, outputs, offsets, strict=True), start=first
        )
    ]


def stress_cases(prose: Content, ids: Content, ending: list[list[int]]) -> dict[str, list[dict]]:
    """Named workloads. `ids` draws random tokens; `ending` holds prompts whose
    answers should reach the end-of-text token early."""
    rng = random.Random("stress")
    base = prose(rng, 700)

    def changed(position: int) -> list[int]:
        """`base` with a different token at one position."""
        other = next(t for t in ids(rng, 50) if t != base[position])
        return [*base[:position], other, *base[position + 1 :]]

    def pressure(steady_prompts, steady_outputs, prompts, outputs, offsets=0):
        return _requests(steady_prompts, steady_outputs, steady=True) + _requests(
            prompts, outputs, offsets, first=4
        )

    def many(content: Content, count: int, length: int) -> list[list[int]]:
        return [content(rng, length) for _ in range(count)]

    near = [changed(p) for p in (0, 126, 127, 128, 129, 255, 256, 511, 512, 639, 640, 698, 699)]
    irregular = sorted([0, 5000, 5000, *(rng.randint(0, 5000) for _ in range(13))])
    return {
        "burst: one-token requests": _requests(many(ids, 24, 1), 1),
        "burst: one-token prompts, long answers": _requests(many(ids, 24, 1), 64),
        "burst: one longest request": _requests(many(prose, 1, MAX_PROMPT), 64),
        "burst: everything at maximum": _requests(many(prose, 24, MAX_PROMPT), 64),
        "burst: chunk edges": _requests(
            [prose(rng, n) for n in CHUNK_EDGES], [1, 2, 64, 17] * 4
        ),
        "burst: random tokens": _requests(
            [ids(rng, rng.randint(1, MAX_PROMPT)) for _ in range(16)], 64
        ),
        "burst: same prompt": _requests([base] * 12 + [base[:640]] * 12, [1, 9, 33] * 8),
        "burst: near matches": _requests([base, *near, base[:699], base[:128]], 24),
        "burst: past end of text": _requests(ending, 48),
        "burst: irregular with idle gaps": _requests(
            [prose(rng, rng.randint(1, MAX_PROMPT)) for _ in irregular],
            [rng.randint(1, 8) for _ in irregular],
            irregular,
        ),
        "pressure: 20 longest at once": pressure(
            many(prose, 4, 128), 64, many(prose, 20, MAX_PROMPT), 16
        ),
        "pressure: one-token newcomers": pressure(
            many(ids, 4, 1), 12, many(ids, 20, 1), 1, [i * 10 for i in range(20)]
        ),
        "pressure: uneven steady prompts": pressure(
            [prose(rng, n) for n in (1, 129, 500, MAX_PROMPT)],
            [64, 12, 40, 12],
            many(prose, 6, 600),
            32,
            [0, 0, 250, 251, 900, 2000],
        ),
        "pressure: newcomer after streams end": pressure(
            many(prose, 4, 128), 12, many(prose, 1, 700), 64, 5000
        ),
    }
