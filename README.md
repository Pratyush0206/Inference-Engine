# Drafts on Two Clocks: an LLM inference engine

A single-GPU serving engine for **Qwen2.5-1.5B (FP16)** on a free Colab T4. It answers
new requests sooner and keeps running answers flowing, without changing a single output token.

Built for the IICPC Winter AI Hackathon '26, Track 1: Algorithmic Inference & LLM Theory.

| Measured on a Colab T4 | Baseline | This engine | Gain |
| --- | ---: | ---: | ---: |
| Burst: p95 time to first token | 9,236 ms | **3,189 ms** | **2.9x** |
| Pressure: p95 worst gap between tokens | 457 ms | **134 ms** | **3.4x** |
| Requests matching the reference output exactly | 100% | **100%** | |

Medians of three trials on the public practice workloads. **Burst** sends many requests
close together. **Pressure** adds long prompts while other answers are streaming.
Raw data: [`results/practice.json`](results/practice.json).

![Time to first token of each Burst request](docs/ttft.png)

## Quick start

Open a Colab notebook, select **Runtime → Change runtime type → T4 GPU**, then run:

```bash
git clone https://github.com/Pratyush0206/Inference-Engine.git
cd Inference-Engine
python benchmark/setup_t4.py
```

**This one command reproduces `results/practice.json`:**

```bash
python run_practice.py
```

It also writes every scheduling decision to `results/decisions.json`. In notebook cells,
put `!` before each command, but use `%cd` instead of `cd`. Or open
[`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) and set `TASK = 'engine'`.

## How it works

With the reference method, one token took about 36 ms, and the CPU spent about 34 ms of that
launching small pieces of GPU work. The engine cuts that cost, then uses the time it
saves to read new prompts between tokens.

```mermaid
flowchart LR
    A[New requests] --> Q[Queue]
    Q --> S{Scheduler}
    S -->|prompt chunk, up to 128 tokens| F[Forward pass]
    S -->|next token of a running answer| F
    P[(Prefix cache)] --> F
    F --> O[Token out]
    F --> S
```

Each call to `step` ([`engine/optimized.py`](engine/optimized.py)) runs one forward pass for one request.

- **Segmented CUDA graphs** ([`engine/forward.py`](engine/forward.py)). Only attention depends
  on the length of the cached text. Everything between the attention steps is recorded once and
  replayed at every length, so 58 graphs are enough. Our first design recorded one graph per
  length: 837 graphs and 9,700 MiB, against 112 MiB now, at about the same speed.
- **Latency-aware scheduler** ([`engine/scheduler.py`](engine/scheduler.py)). It reads a prompt
  chunk when the running answers can spare the time, aiming for gaps under 100 ms. When five
  answers are running and more requests are queued, it finishes answers first.
- **Prefix reuse** ([`engine/prefix.py`](engine/prefix.py)). If a prompt starts with the same
  128-token chunks as an earlier one, their cache is copied instead of recomputed.

### Why there is no batching

In FP16, changing the shape of a calculation can change its rounding, which is enough to swap
two tokens with nearly equal scores. We tested the usual speedups against the reference:

| Technique | Prompts with identical output |
| --- | ---: |
| Prefix reuse (used) | 257 of 257 |
| Whole prompt at once | 256 of 257 |
| Fixed-size, padded cache | 294 of 300 |
| Several tokens per forward | 293 of 300 |
| Batched decode | 290 of 300 |

Exact output was the first requirement, so the engine never batches or pads.

## Results

Practice workloads, medians of three trials. The **ablation** is the same engine with CUDA graphs off.

| Workload | Metric | Baseline | Ablation | Optimized |
| --- | --- | ---: | ---: | ---: |
| Burst | p95 time to first token (ms) | 9,236 | 5,624 | **3,189** |
| Burst | Makespan (ms) | 12,832 | 10,437 | **6,364** |
| Burst | Peak allocated (MiB) | 3,044 | 3,266 | 3,265 |
| Pressure | p95 worst gap (ms) | 457 | 265 | **134** |
| Pressure | p95 time to first token (ms) | 13,286 | 10,682 | **6,941** |
| Pressure | Makespan (ms) | 14,967 | 12,306 | **8,015** |
| Pressure | Peak allocated (MiB) | 3,085 | 3,270 | 3,270 |

![Gaps between the tokens of one steady stream](docs/gaps.png)

**What each choice adds**, measured by switching it off ([`results/proof.json`](results/proof.json)):

| Variant | Burst p95 wait | Pressure p95 worst gap |
| --- | ---: | ---: |
| Submitted engine | 3,164 ms | 133 ms |
| Without the queue rule | 3,872 ms | 185 ms |
| Without prefix reuse | 3,969 ms | 135 ms |

**Other checks on the T4**

- The organisers' canary passed in a fresh process.
- All 20 edge-case stress workloads passed. The slowest took 41 s, against a limit of 90 s.

### Limits

- Gains are smallest with few requests and no repeated text, because there is nothing to reorder or reuse.
- The queue rule helps the slowest requests at the cost of some in the middle. One Burst
  request, b5, waited 2.4 s instead of the baseline's 2.2 s, though not in the repeat run below.
- Colab timings vary. The baseline's Burst wait ranged from 7.7 s to 9.2 s across sessions. A full repeat ten days
  later was exact again, with smaller gains: 2.6x on Burst and 2.8x on Pressure
  ([`results/practice_rerun.json`](results/practice_rerun.json)).
- It is built for one model on one GPU, with up to eight active requests.

## Experiments

Each command writes its raw results to `results/`.

| Command | Purpose | Needs |
| --- | --- | --- |
| `python -m experiments.fresh burst` | One workload in a fresh process, plus the official canary | T4 |
| `python -m experiments.stress` | Edge-case workloads: exactness, guards and the deadline | T4 |
| `python -m experiments.proof` | Effect of single design choices | T4 |
| `python -m experiments.suite` | Estimated score on random judge-style workloads | T4 |
| `python -m experiments.suite --designs segmented full --out results/designs.json` | Segmented graphs against one graph per length | T4 |
| `python -m experiments.fast_forward` | Exactness and speed of the fast forwards | T4 |
| `python -m experiments.probe` | Which speedups keep output exact | T4 |
| `python -m experiments.proof --simulate` | How often an earlier, stricter rule fails | CPU |
| `python -m experiments.simulate` | Scheduler settings on simulated time | CPU |

## Tests

105 tests run on a CPU with a tiny random Qwen2 model, so no weights are downloaded. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install transformers==5.15.1 pytest
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pytest
```

## Project layout

| Path | Purpose |
| --- | --- |
| `report.pdf` | The project report |
| `submission.py` | Judge entry point: `make_engine(context, variant)` |
| `engine/` | Baseline and optimized engines, forwards, scheduler and prefix cache |
| `run_practice.py` | The practice experiment |
| `practice/` | Replay driver, contract checks, reference outputs, metrics and workloads |
| `experiments/` | T4 measurements and scheduler simulation |
| `results/` | Raw results of every experiment |
| `tests/` | CPU tests |
| `docs/` | Charts used in this README |
| `benchmark/`, `public-workloads.json`, `adapter-canary.json`, `public-oracle.json` | Supplied by the organisers |
| `public-inputs.json` | Output of `benchmark/prepare_inputs.py` |
