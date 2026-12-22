# Inference Engine: Drafts on Two Clocks

A single-GPU serving engine for Qwen2.5-1.5B (FP16) on a Colab T4. It aims to
reduce time to first token and streaming stalls while keeping output identical
to greedy decoding.

## How it works

`make_engine` in `submission.py` returns an engine that runs one forward per step:

1. **Fast exact forwards** (`engine/forward.py`). Only attention depends on the
   cache length, so everything between attentions is recorded once as CUDA graphs
   (58 in total) and replayed at every length. There is no padding or batching,
   because changing tensor shapes can flip near-tied tokens in FP16.
2. **Gap-aware scheduling** (`engine/scheduler.py`). Prefill uses the time that running
   streams can spare. When requests are queued, streams close to finishing go first.
3. **Prefix reuse** (`engine/prefix.py`). Prompt chunks already computed in the same
   replay are copied instead of recomputed.

The `ablation` variant is the same engine with CUDA graphs turned off.

## Run on a Colab T4

Select **Runtime → Change runtime type → T4 GPU**, then from the repository root:

```bash
python benchmark/setup_t4.py
```

This command reproduces `results/practice.json`, and writes the engine's scheduling
decisions to `results/decisions.json`:

```bash
python run_practice.py
```

`notebooks/colab_run.ipynb` runs these on Colab: set `TASK` to `engine` for the command
above. Other experiments:

| Command | Purpose |
| --- | --- |
| `python -m experiments.fresh burst` | Run one workload in a fresh process, as in judging, and check the official canary (T4) |
| `python -m experiments.proof` | Measure the effect of single design choices (T4); `--simulate` runs on CPU |
| `python -m experiments.stress` | Check edge-case workloads for exactness, guards and the deadline (T4) |
| `python -m experiments.suite` | Estimate the score on random judge-style workloads (T4) |
| `python -m experiments.suite --designs segmented full --out results/designs.json` | Compare the submitted graphs with one full graph per cache length (T4) |
| `python -m experiments.fast_forward` | Check and time the fast forwards (T4) |
| `python -m experiments.probe` | Test which speedups keep output exact (T4) |
| `python -m experiments.simulate` | Compare scheduler settings on simulated time (CPU) |

## Test on CPU

Tests use a tiny random Qwen2 model, so no weights are downloaded. With Python
installed, on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install transformers==5.15.1 pytest
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pytest
```

## Layout

| Path | Purpose |
| --- | --- |
| `submission.py` | Judge adapter, `make_engine(context, variant)` |
| `engine/` | Baseline and optimized engines, forwards, scheduler and prefix cache |
| `practice/` | Replay driver, contract checks, oracle, metrics and random workloads |
| `run_practice.py` | Practice experiment command |
| `experiments/` | T4 measurements and scheduler simulation |
| `benchmark/`, `public-workloads.json`, `adapter-canary.json`, `public-oracle.json` | Supplied by the organisers |
| `public-inputs.json` | Output of `benchmark/prepare_inputs.py` |
| `tests/` | CPU tests |
