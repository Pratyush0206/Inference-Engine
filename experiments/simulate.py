"""Estimate latency scores on CPU by running the real schedulers on simulated time.

Forward costs come from T4 measurements. The simulation has no timing noise, so
it ranks policies; the T4 decides the real numbers.

Run from the repository root: python -m experiments.simulate
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from engine.baseline import BaselineEngine
from engine.executor import CHUNK_TOKENS
from engine.optimized import ABLATION, OPTIMIZED, EngineConfig, OptimizedEngine
from practice.driver import replay
from practice.metrics import latency_points, summarize
from practice.workloads import FAMILIES, random_ids

ROOT = Path(__file__).resolve().parents[1]
CONTENT = random_ids(1000)


class SimulatedClock:
    def __init__(self):
        self.ms = 0.0

    def now(self) -> float:
        return self.ms

    def wait_until(self, target_ms: float) -> None:
        self.ms = max(self.ms, target_ms)


class ReferenceCosts:
    """Replaces the baseline's Executor; averages from the T4 baseline run."""

    def __init__(self, clock: SimulatedClock):
        self.clock, self.logits = clock, torch.zeros(1)

    def prefill_chunk(self, state):
        self.clock.ms += 36 if state.prefilled else 40
        state.prefilled = min(state.prefilled + CHUNK_TOKENS, len(state.prompt_ids))
        return None if state.in_prefill else self.logits

    def decode(self, state):
        self.clock.ms += 37
        return self.logits


class FastCosts:
    """Replaces the fast forwards; medians from results/fast_forward.json."""

    def __init__(self, clock: SimulatedClock, graphs: str):
        self.clock, self.use_graphs, self.logits = clock, graphs != "none", torch.zeros(1)

    def new_cache(self) -> torch.Tensor:
        return torch.zeros(1, 1, 1, 832, 1)

    def wait(self) -> None:
        pass  # simulated work is already included in the clock

    def run(self, token_ids: list[int], cache: torch.Tensor, start: int) -> torch.Tensor:
        if len(token_ids) > 1:
            first = 30 if self.use_graphs and len(token_ids) == CHUNK_TOKENS else 41
            self.clock.ms += 29 if start else first
        else:
            self.clock.ms += 17.4 + 0.0056 * start if self.use_graphs else 29
        return self.logits


def simulate(fixture: list[dict], config: EngineConfig | None) -> dict:
    """Replay one workload; config None means the baseline."""
    clock = SimulatedClock()
    if config is None:
        engine = BaselineEngine(SimpleNamespace(target=None, device="cpu", max_active=8))
        engine.executor = ReferenceCosts(clock)
    else:
        engine = OptimizedEngine(FastCosts(clock, config.graphs), 8, config, clock.now)
    trial = replay(engine, fixture, clock)
    return summarize(trial, fixture, trial.token_ids)


def score(suite: dict[str, list], config: EngineConfig) -> dict:
    """Average latency points per family, and how many traces broke a guard."""
    result = {}
    for family, traces in suite.items():
        points = [
            latency_points([base], [simulate(fixture, config)], family == "pressure")
            for fixture, base in traces
        ]
        result[family] = round(sum(points) / len(points), 2)
        result[f"{family}_zeros"] = points.count(0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=int, default=100, help="random traces per family")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--gaps", type=float, nargs="*", default=[OPTIMIZED.gap_target_ms])
    args = parser.parse_args()

    practice = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
    seeds = range(args.first_seed, args.first_seed + args.traces)
    fixtures = {
        "practice": {family: [practice[family]] for family in FAMILIES},
        "random": {family: [make(s, CONTENT) for s in seeds] for family, make in FAMILIES.items()},
    }
    suites = {
        name: {family: [(f, simulate(f, None)) for f in items] for family, items in group.items()}
        for name, group in fixtures.items()
    }
    configs = {f"optimized, gap {gap:g} ms": replace(OPTIMIZED, gap_target_ms=gap) for gap in args.gaps}
    configs["no prefix reuse"] = replace(OPTIMIZED, reuse_prefixes=False)
    configs["ablation (no graphs)"] = ABLATION
    for name, config in configs.items():
        print(name, *(f"\n   {suite}: {score(traces, config)}" for suite, traces in suites.items()))


if __name__ == "__main__":
    main()
