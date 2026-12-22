"""Measure the report's claims about individual design choices on a T4.

Each choice is switched off in turn, on the practice workloads and on two
workloads where simulation says the early, stricter queue rule breaks a guard.

Run from the repository root: python -m experiments.proof
On a CPU, --simulate counts how often that early rule breaks the guard.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from engine.baseline import BaselineEngine
from engine.executor import CHUNK_TOKENS, lowest_argmax
from engine.optimized import OPTIMIZED, OptimizedEngine
from engine.scheduler import Scheduler
from experiments.simulate import CONTENT, FastCosts, SimulatedClock, simulate
from practice.driver import WARMUP, replay
from practice.metrics import GUARD_RATIO, summarize
from practice.oracle import oracle_outputs
from practice.workloads import pressure
from run_practice import ROOT, WORKLOADS, load_context, require_t4, run_trial
from submission import _forward

STRICT_RULE_SEEDS = (130, 167)  # the two worst of --simulate


class StrictScheduler(Scheduler):
    """The early rule: enough running streams stop prefill, even with no queue."""

    def choose(self, now, active, queued):
        streams = [s for s in active if s.decoding]
        return super().choose(now, streams if len(streams) >= self.max_streams else active, queued)


# With eight streams running nothing is left to prefill, so a limit of 8 never applies.
CONFIGS = {
    "submitted": OPTIMIZED,
    "no queue rule": replace(OPTIMIZED, max_streams=8),
    "no prefix reuse": replace(OPTIMIZED, reuse_prefixes=False),
    "strict queue rule": OPTIMIZED,
}


def with_rule(engine: OptimizedEngine, name: str) -> OptimizedEngine:
    if name == "strict queue rule":
        engine.scheduler = StrictScheduler(OPTIMIZED.gap_target_ms, OPTIMIZED.max_streams)
    return engine


def build(context, name: str):
    if name == "baseline":
        return BaselineEngine(context)
    config = CONFIGS[name]
    forward = _forward(context.target, config.graphs)
    return with_rule(OptimizedEngine(forward, context.max_active, config), name)


def measure(context, fixture: list[dict], names: list[str], trials: int) -> dict:
    """Every trial's metrics, plus each request's median wait, for each variant."""
    expected = oracle_outputs(context.target, context.device, fixture)
    result = {}
    for name in names:
        runs = [
            SimpleNamespace(**run_trial(lambda: build(context, name), fixture)[0])
            for _ in range(trials)
        ]
        rows = [summarize(run, fixture, expected) for run in runs]
        result[name] = {
            "trials": rows,
            "median": {
                key: median(row[key] for row in rows)
                for key in rows[0]
                if rows[0][key] is not None
            },
            "ttft_ms": {
                r["request_id"]: median(
                    run.commit_ms[r["request_id"]][0] - run.scheduled_arrival_ms[r["request_id"]]
                    for run in runs
                )
                for r in fixture
            },
        }
        print(f"  {name}: {result[name]['median']}", flush=True)
    return result


def launch_times(context, repeats: int = 30, cached: int = 4 * CHUNK_TOKENS) -> dict:
    """Median ms until a decode call returns, and until its token is on the CPU."""
    result = {}
    for name, graphs in (("without graphs", "none"), ("submitted", OPTIMIZED.graphs)):
        forward = _forward(context.target, graphs)
        cache = forward.new_cache()
        for start in range(0, cached, CHUNK_TOKENS):
            forward.run([17] * CHUNK_TOKENS, cache, start)
        launch, total = [], []
        for _ in range(repeats):
            forward.wait()
            started = time.perf_counter()
            logits = forward.run([17], cache, cached)
            launched = time.perf_counter()
            lowest_argmax(logits)
            total.append((time.perf_counter() - started) * 1000)
            launch.append((launched - started) * 1000)
        result[name] = {"launch_ms": median(launch), "total_ms": median(total)}
    return result


def simulate_strict_rule(count: int) -> dict:
    """How many random Pressure workloads break the first-token guard, and the worst."""
    broken = {"submitted": [], "strict queue rule": []}
    for seed in range(count):
        fixture = pressure(seed, CONTENT)
        baseline = simulate(fixture, None)["p95_ttft_ms"]
        for name, found in broken.items():
            clock = SimulatedClock()
            engine = OptimizedEngine(FastCosts(clock, OPTIMIZED.graphs), 8, OPTIMIZED, clock.now)
            trial = replay(with_rule(engine, name), fixture, clock)
            ratio = summarize(trial, fixture, trial.token_ids)["p95_ttft_ms"] / baseline
            if ratio > GUARD_RATIO:
                found.append((round(ratio, 2), seed))
    return {
        name: {"workloads": count, "broken": len(found), "worst": sorted(found, reverse=True)[:5]}
        for name, found in broken.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--workloads", type=int, default=300, help="for --simulate")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "proof_simulated.json" if args.simulate else "proof.json"
    out = args.out or ROOT / "results" / name
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.simulate:
        result = simulate_strict_rule(args.workloads)
        print(json.dumps(result, indent=2))
    else:
        result = {"gpu": require_t4(), "workloads": {}}
        context = load_context()
        fixtures = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
        cases = {w: (fixtures[w], list(CONFIGS)[:3]) for w in WORKLOADS}
        for seed in STRICT_RULE_SEEDS:
            variants = ["baseline", "submitted", "strict queue rule"]
            cases[f"random pressure {seed}"] = (pressure(seed, CONTENT), variants)
        for variant in ("baseline", "submitted"):
            replay(build(context, variant), WARMUP)
        result["decode_after_512_tokens"] = launch_times(context)
        print(json.dumps(result["decode_after_512_tokens"], indent=2), flush=True)
        for case, (fixture, variants) in cases.items():
            print(case, flush=True)
            result["workloads"][case] = measure(context, fixture, variants, args.trials)
            out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
