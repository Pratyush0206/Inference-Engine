"""Check exactness, guards and the deadline on edge-case workloads (T4).

Run from the repository root: python -m experiments.stress
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from engine.optimized import OPTIMIZED
from experiments.suite import build, prose
from practice.driver import WARMUP, replay
from practice.metrics import latency_points, summarize
from practice.oracle import first_mismatches, oracle_outputs
from practice.stress import stress_cases
from practice.workloads import FAMILIES, random_ids
from run_practice import ROOT, load_context, require_t4, run_trial

CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid",
    "Egypt": "Cairo", "Peru": "Lima", "Kenya": "Nairobi", "Norway": "Oslo",
}  # fmt: skip


def ending_prompts(tokenizer) -> list[list[int]]:
    """Questions after examples that each stop at once, so the answer should too."""
    examples = [f"Q: Capital of {c}?\nA: {a}<|endoftext|>" for c, a in CAPITALS.items()]
    return [
        tokenizer.encode(
            "".join(examples[:i] + examples[i + 1 :]) + f"Q: Capital of {country}?\nA:",
            add_special_tokens=False,
        )
        for i, country in enumerate(CAPITALS)
    ]


def all_cases(tokenizer, random_traces: int) -> dict[str, list[dict]]:
    """The handmade cases, plus random workloads made of random tokens."""
    ids = random_ids(tokenizer.vocab_size)
    cases = stress_cases(prose(tokenizer), ids, ending_prompts(tokenizer))
    for family, make in FAMILIES.items():
        for seed in range(7000, 7000 + random_traces):
            cases[f"{family}: random tokens, seed {seed}"] = make(seed, ids)
    return cases


def run_variant(context, variant: str, fixture: list[dict], expected: dict, trials: int) -> dict:
    """Replay one engine; a crash, contract violation or timeout becomes an error."""
    result = {"summaries": [], "finished_ms": [], "mismatches": [], "error": None}
    for _ in range(trials):
        try:
            record, _ = run_trial(lambda: build(context, variant), fixture)
        except Exception as error:  # keep testing the other cases
            result["error"] = f"{type(error).__name__}: {error}"
            break
        trial = SimpleNamespace(**record)
        result["summaries"].append(summarize(trial, fixture, expected))
        result["finished_ms"].append(max(times[-1] for times in trial.commit_ms.values()))
        result["mismatches"] += [str(m) for m in first_mismatches(expected, trial.token_ids)]
    return result


def run_case(context, name: str, fixture: list[dict], trials: int) -> dict:
    """One baseline trial, and `trials` of the submitted engine, against the oracle."""
    expected = oracle_outputs(context.target, context.device, fixture)
    baseline = run_variant(context, "baseline", fixture, expected, 1)
    ours = run_variant(context, OPTIMIZED.graphs, fixture, expected, trials)
    result = {
        "requests": len(fixture),
        "answers_past_end_of_text": sum(context.eos_id in t[:-1] for t in expected.values()),
        "passed": not ours["error"] and not ours["mismatches"],
        "baseline": baseline,
        "optimized": ours,
    }
    if not baseline["error"] and not ours["error"]:
        pressure = name.startswith("pressure")
        ratios = {
            key: median(s[key] for s in ours["summaries"]) / baseline["summaries"][0][key]
            for key in ("makespan_ms", "p95_ttft_ms")
        }
        points = latency_points(baseline["summaries"], ours["summaries"], pressure)
        result.update(ratios=ratios, latency_points=points)
        result["passed"] = result["passed"] and points > 0  # zero means a broken guard
    return result


def main() -> None:
    from transformers import AutoTokenizer

    from benchmark.prepare_inputs import TARGET, TARGET_REVISION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=2, help="trials of the submitted engine")
    parser.add_argument("--random-traces", type=int, default=3, help="per family")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "stress.json")
    args = parser.parse_args()

    result = {"gpu": require_t4(), "cases": {}}
    context = load_context()
    cases = all_cases(
        AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION), args.random_traces
    )
    for variant in ("baseline", OPTIMIZED.graphs):
        replay(build(context, variant), WARMUP)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for index, (name, fixture) in enumerate(cases.items(), start=1):
        case = result["cases"][name] = run_case(context, name, fixture, args.trials)
        ours = case["optimized"]
        ratios = {k: round(v, 2) for k, v in case.get("ratios", {}).items()}
        print(
            f"[{index}/{len(cases)}] {'PASS' if case['passed'] else 'FAIL'} {name}: "
            f"points {case.get('latency_points', 0):.1f}, ratios {ratios}, "
            f"finished in {max(ours['finished_ms'], default=0) / 1000:.1f} s, "
            f"past end of text {case['answers_past_end_of_text']}, "
            f"mismatches {ours['mismatches']}, "
            f"errors {[e for e in (case['baseline']['error'], ours['error']) if e]}",
            flush=True,
        )
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    failed = [name for name, case in result["cases"].items() if not case["passed"]]
    result["failed"] = failed
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{len(cases) - len(failed)} of {len(cases)} cases passed. Failed: {failed}")


if __name__ == "__main__":
    main()
