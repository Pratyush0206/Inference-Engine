"""Estimate the numerical score on the T4, using random judge-style workloads.

Run from the repository root: python -m experiments.suite
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

import submission
from engine.baseline import BaselineEngine
from practice.driver import WARMUP, replay
from practice.metrics import correctness_points, latency_points, summarize
from practice.oracle import first_mismatches, oracle_outputs
from practice.workloads import FAMILIES, Content
from run_practice import ROOT, load_context, require_t4, run_trial


def build(context, variant: str):
    """The baseline, or the optimized engine with the named graph design."""
    if variant == "baseline":
        return BaselineEngine(context)
    return submission.build_engine(context, replace(submission.OPTIMIZED, graphs=variant))


def prose(tokenizer) -> Content:
    """Prompt content cut from the English documentation shipped with Python."""
    from pydoc_data.topics import topics

    ids = tokenizer.encode("\n".join(topics.values()), add_special_tokens=False)

    def content(rng, length):
        start = rng.randrange(len(ids) - length)
        return ids[start : start + length]

    return content


def run_trace(context, family: str, fixture: list[dict], trials: int, designs: list[str]) -> dict:
    """Score each design on one workload as the judge does: medians of repeated trials."""
    expected = oracle_outputs(context.target, context.device, fixture)
    summaries = {}
    mismatches = []
    for variant in ("baseline", *designs):
        summaries[variant] = []
        for _ in range(trials):
            record, _ = run_trial(lambda: build(context, variant), fixture)
            trial = SimpleNamespace(**record)
            summaries[variant].append(summarize(trial, fixture, expected))
            mismatches += [f"{variant}: {m}" for m in first_mismatches(expected, trial.token_ids)]
    return {
        "requests": len(fixture),
        "latency_points": {
            d: latency_points(summaries["baseline"], summaries[d], family == "pressure")
            for d in designs
        },
        "correctness_points": {d: correctness_points(summaries[d]) for d in designs},
        "mismatches": mismatches,
        "summaries": summaries,
    }


def main() -> None:
    from transformers import AutoTokenizer

    from benchmark.prepare_inputs import TARGET, TARGET_REVISION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=int, default=4, help="workloads per family")
    parser.add_argument("--first-seed", type=int, default=9000)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--designs", nargs="+", default=[submission.OPTIMIZED.graphs])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "suite.json")
    args = parser.parse_args()

    result = {"gpu": require_t4(), "families": {}}
    context = load_context()
    content = prose(AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION))
    result["gpu_used_mib_after_warmup"] = {}
    for variant in ("baseline", *args.designs):  # each design adds to the one before
        replay(build(context, variant), WARMUP)
        free, total = torch.cuda.mem_get_info()
        result["gpu_used_mib_after_warmup"][variant] = round((total - free) / 2**20)
    print(f"GPU MiB in use after warmup: {result['gpu_used_mib_after_warmup']}", flush=True)

    traces = []
    for family, make in FAMILIES.items():
        result["families"][family] = {}
        for seed in range(args.first_seed, args.first_seed + args.traces):
            trace = run_trace(context, family, make(seed, content), args.trials, args.designs)
            result["families"][family][seed] = trace
            traces.append(trace)
            print(
                f"{family} {seed}: {trace['requests']} requests, "
                f"latency {trace['latency_points']}, "
                f"correctness {trace['correctness_points']}, "
                f"mismatches {trace['mismatches']}",
                flush=True,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    result["estimate"] = {}
    for design in args.designs:
        points = {
            family: sum(t["latency_points"][design] for t in rows.values()) / len(rows)
            for family, rows in result["families"].items()
        }
        points["correctness"] = sum(t["correctness_points"][design] for t in traces) / len(traces)
        result["estimate"][design] = {**points, "total_of_70": sum(points.values())}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["estimate"], indent=2))


if __name__ == "__main__":
    main()
