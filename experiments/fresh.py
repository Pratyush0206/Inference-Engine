"""Run one practice workload the way the organisers describe judging (T4).

Each private trace gets a fresh worker process: engine initialization, warmup,
then repeated timed replays. This script does the same in its own process, runs
no oracle before the replays, and checks the official Qwen canary at the end.

Run from the repository root: python -m experiments.fresh burst
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

from benchmark.prepare_inputs import TARGET_REVISION
from practice.driver import WARMUP, replay
from practice.metrics import summarize
from practice.oracle import oracle_outputs
from run_practice import ROOT, WORKLOADS, build_engine, load_context, require_t4, run_trial

# Limits stated by the organisers on 21 Dec 2026.
INIT_LIMIT_S, WARMUP_LIMIT_S = 120, 90


def timed(call):
    started = time.perf_counter()
    result = call()
    return result, round(time.perf_counter() - started, 2)


def check_canary(context, canary: dict) -> dict:
    """Compare our oracle and our engine with the organisers' reference tokens."""
    request, expected = canary["request"], canary["expected_token_ids"]
    engine = build_engine(context, "optimized")
    tokens = {
        "expected": expected,
        "oracle": oracle_outputs(context.target, context.device, [request])["canary"],
        "optimized": replay(engine, [request]).token_ids["canary"],
    }
    return {**tokens, "passed": tokens["oracle"] == tokens["optimized"] == expected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "results" / f"fresh_{args.workload}.json"
    fixture = json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))[args.workload]
    canary = json.loads((ROOT / "public-oracle.json").read_text(encoding="utf-8"))
    assert canary["revision"] == TARGET_REVISION, "The canary is for another model revision."

    gpu = require_t4()
    context = load_context()
    engine, init_s = timed(lambda: build_engine(context, "optimized"))
    _, warmup_s = timed(lambda: replay(engine, WARMUP))
    records = [
        run_trial(lambda: build_engine(context, "optimized"), fixture)[0]
        for _ in range(args.trials)
    ]
    expected = oracle_outputs(context.target, context.device, fixture)
    result = {
        "gpu": gpu,
        "init_s": init_s,
        "warmup_s": warmup_s,
        "within_limits": init_s < INIT_LIMIT_S and warmup_s < WARMUP_LIMIT_S,
        "trials": [summarize(SimpleNamespace(**r), fixture, expected) for r in records],
        "canary": check_canary(context, canary),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("CANARY", "PASS" if result["canary"]["passed"] else "FAIL", flush=True)


if __name__ == "__main__":
    main()
