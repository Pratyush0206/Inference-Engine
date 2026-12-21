"""Run the public practice experiment on a Colab T4 and write the raw results."""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import Qwen2ForCausalLM

from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from engine.baseline import BaselineEngine
from practice.driver import WARMUP, replay
from practice.metrics import summarize
from practice.oracle import first_mismatches, oracle_outputs, top_logits
from submission import make_engine

ROOT = Path(__file__).resolve().parent
WORKLOADS = ("burst", "pressure")
VARIANTS = ("baseline", "optimized", "ablation")


def require_t4() -> str:
    """Return the GPU name, or stop: timings from other GPUs are not valid."""
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU"
    if name.split()[-1] != "T4":
        raise SystemExit(f"This experiment needs a Colab T4; found {name}.")
    return name


def load_context() -> SimpleNamespace:
    """Load the pinned target the way the brief describes the judge's context."""
    target = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=torch.float16, attn_implementation="sdpa"
    )
    target = target.to("cuda").eval()
    return SimpleNamespace(
        target=target, device="cuda", eos_id=target.config.eos_token_id, max_active=8
    )


def build_engine(context, variant: str):
    return BaselineEngine(context) if variant == "baseline" else make_engine(context, variant)


def run_trial(context, variant: str, fixture: list[dict]) -> tuple[dict, list[dict]]:
    """One measured replay with fresh engine state; returns its record and decisions."""
    engine = build_engine(context, variant)
    gc.collect()  # release the previous engine's cache before resetting the peak
    torch.cuda.reset_peak_memory_stats()
    trial = replay(engine, fixture)
    record = {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20, **asdict(trial)}
    return record, getattr(engine, "trace", [])


def report(context, name: str, fixture: list[dict], expected: dict, record: dict) -> None:
    """Print one trial's metrics and diagnose any wrong token."""
    trial = SimpleNamespace(**record)
    print(f"  {name}: {summarize(trial, fixture, expected)}", flush=True)
    requests = {r["request_id"]: r for r in fixture}
    for miss in first_mismatches(expected, trial.token_ids):
        print(f"    MISMATCH {miss}")
        if miss.expected is not None:
            top = top_logits(context.target, context.device, requests[miss.request_id], miss.position)
            print(f"      oracle top logits: {top}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    gpu = require_t4()
    fixtures = json.loads(args.inputs.read_text(encoding="utf-8"))
    context = load_context()
    results = {
        "environment": {
            "gpu": gpu,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {},
    }
    decisions = {}
    for workload in WORKLOADS:
        fixture = fixtures[workload]
        expected = oracle_outputs(context.target, context.device, fixture)
        results["workloads"][workload] = {}
        for variant in args.variants:
            print(f"{workload} / {variant}", flush=True)
            replay(build_engine(context, variant), WARMUP)
            runs = [run_trial(context, variant, fixture) for _ in range(args.trials)]
            trials = [record for record, _ in runs]
            if runs[0][1]:
                decisions[f"{workload}/{variant}/trial 1"] = runs[0][1]
            for index, record in enumerate(trials, start=1):
                report(context, f"trial {index}", fixture, expected, record)
            results["workloads"][workload][variant] = {"trials": trials}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    if decisions:
        trace_path = args.out.with_name("decisions.json")
        trace_path.write_text(json.dumps(decisions, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {trace_path}")


if __name__ == "__main__":
    main()
