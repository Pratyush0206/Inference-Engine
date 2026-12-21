"""Reference outputs: each request alone, 128-token chunks, greedy decoding."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from engine.executor import Executor, lowest_argmax
from engine.state import RequestState


def _run_alone(executor: Executor, request: dict):
    """Yield (token, logits) for every output position of one request."""
    state = RequestState.from_request(request)
    logits = None
    while state.in_prefill:
        logits = executor.prefill_chunk(state)
    while True:
        token = lowest_argmax(logits)
        state.committed.append(token)
        yield token, logits
        if state.done:
            return
        logits = executor.decode(state)


def oracle_outputs(target, device: str, fixture: list[dict]) -> dict[str, list[int]]:
    executor = Executor(target, device)
    return {r["request_id"]: [token for token, _ in _run_alone(executor, r)] for r in fixture}


@dataclass
class Mismatch:
    request_id: str
    position: int  # zero-based output position
    expected: int | None
    actual: int | None


def first_mismatches(expected: dict[str, list[int]], actual: dict[str, list[int]]) -> list[Mismatch]:
    """First differing token of each wrong request; None marks a missing token."""
    found = []
    for request_id, want in expected.items():
        got = actual.get(request_id, [])
        for position in range(max(len(want), len(got))):
            a = want[position] if position < len(want) else None
            b = got[position] if position < len(got) else None
            if a != b:
                found.append(Mismatch(request_id, position, a, b))
                break
    return found


def top_logits(target, device: str, request: dict, position: int, k: int = 5) -> list[tuple[int, float]]:
    """Oracle's top-k (token, logit) at one position; a tiny gap means a near tie."""
    for index, (_, logits) in enumerate(_run_alone(Executor(target, device), request)):
        if index == position:
            values, tokens = torch.topk(logits.float(), k)
            return list(zip(tokens.tolist(), values.tolist()))
    raise IndexError(f"{request['request_id']} has no output position {position}")
