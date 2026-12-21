# Inference Engine: Drafts on Two Clocks

A single-GPU serving engine for Qwen2.5-1.5B (FP16) on a Colab T4. It aims to
reduce time to first token and streaming stalls while keeping output identical
to greedy decoding.

**Status:** the baseline engine, oracle and practice harness are implemented.
The `optimized` and `ablation` variants are not implemented yet.

## Run on a Colab T4

Select **Runtime → Change runtime type → T4 GPU**, then from the repository root:

```bash
python benchmark/setup_t4.py
python run_practice.py --variants baseline --out results/baseline.json
```

Once all variants exist, this command will reproduce `results/practice.json`:

```bash
python run_practice.py
```

`notebooks/colab_run.ipynb` runs the same steps.

To measure forward costs and check which speedups keep output exact:

```bash
python -m experiments.probe
python -m experiments.fast_forward
```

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
| `engine/` | Request state, model forwards and baseline scheduler |
| `practice/` | Replay driver, contract checks, oracle and metrics |
| `run_practice.py` | Practice experiment command |
| `experiments/` | T4 measurements that inform the engine design |
| `benchmark/`, `public-workloads.json`, `adapter-canary.json` | Supplied with the participant kit |
| `public-inputs.json` | Output of `benchmark/prepare_inputs.py` |
| `tests/` | CPU tests |
