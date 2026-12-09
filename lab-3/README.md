# Lab 3: diffusion language models and decision models

- Part 1: Fast-dLLM v2 1.5B against its parent Qwen2.5-1.5B-Instruct (`src/lab3/part1/`)
- Part 2: Qwen3-0.6B decision readouts R0-R3 (`src/lab3/part2/`)

Settings and seeds: `config.yaml`. Outputs go to `outputs/` (not in git), or to `/kaggle/working/outputs` on Kaggle.
Package metadata and the lockfile: `pyproject.toml`, `uv.lock`.

## Part 1: diffusion decoding against its autoregressive parent

Report: [`report/part1.md`](report/part1.md). Pre-registered predictions: [`PREDICTIONS.md`](PREDICTIONS.md).
Every step is a command of `scripts/part1.sh`; the settings are in `config.yaml` → `part1`.

### Kaggle setup (GPU T4, internet on)
```bash
!git clone https://github.com/PavloKhomenko/ai500-labs.git   # until the PR is merged: add -b lab3-part1
!bash ai500-labs/lab-3/scripts/part1.sh setup
```
`setup` installs the package (transformers 4.53.1: the remote code of Fast-dLLM v2 needs it), clones the official
HumanEval harness at commit `b9453e8` into `lab-3/.human-eval/` and checks that both import. The models are public,
so no token is needed. Results go to `/kaggle/working/outputs/part1/`; download them before the session ends.

### Steps
Times are for one Tesla T4.

| step | command | what it does | time |
|---|---|---|---|
| 1 | `part1.sh parent gsm8k`<br>`part1.sh parent humaneval` | parent with its KV cache, greedy, batch 16, on the 300 GSM8K problems / 164 HumanEval problems | 6 min / 3 min |
| 3 | `part1.sh verify` | sampler tests on the GPU: τ = 0.9 vs `model.generate` (20 problems), low-confidence k = 1 vs τ = 1.0, batch of 8 vs one by one (threshold and random) | |
| 4 | `part1.sh sweep` | 12 GSM8K configurations + HumanEval at τ = 1.0 and 0.9, batch 16; finished configurations are skipped, so an interrupted run resumes | 84 min |
| 5 | `part1.sh timing` | tokens/s, calls per token and time per call on 48 problems: parent, τ ∈ {1.0, 0.9, 0.7} and the best fixed-k at batch 1; parent and τ = 0.9 at batch 4 and 16. Run it alone on the GPU, after the sweep | 35 min |
| 6 | `part1.sh evaluate` | tables with Wilson intervals, paired McNemar tests and bootstrap intervals, and the three figures; CPU only | seconds |

Step 2 (the batched sampler) is the code in `src/lab3/part1/sampler.py`, used by steps 3–5.

Useful options:
- `parent gsm8k --limit 5`, `sweep --limit 16`: smoke tests on the first problems (saved with a `_limitN` suffix).
- `sweep --task gsm8k --only threshold_0.9 random_2`: run selected configurations.
- `timing --fixed_k margin_2`: choose the fixed-k row by hand instead of taking the best one from the sweep.
- `GPU=1 bash .../part1.sh sweep`: use the second T4.

### Locally (CPU)
```bash
cd lab-3
uv sync
uv run pytest                          # scoring, HumanEval harness, sampler tests on a tiny model
bash scripts/part1.sh evaluate         # rebuilds the tables and figures from results/part1/
```
The HumanEval harness test is skipped unless the harness is cloned (`HUMAN_EVAL_DIR`, default `lab-3/.human-eval`).

### Files
| path | contents |
|---|---|
| `config.yaml` → `part1` | models, dtype, lengths, prompts, sweep and timing settings; global `seed: 42` |
| `data/gsm8k_sample.json` | the 300 GSM8K test indices, drawn once with seed 42 |
| `src/lab3/part1/data.py`, `scoring.py`, `humaneval.py` | prompts, answer extraction and scoring, the HumanEval harness wrapper |
| `src/lab3/part1/models.py`, `baseline.py` | model loading, prompt check, the parent baseline |
| `src/lab3/part1/sampler.py` | the batched sampler with the threshold, low-confidence, margin and random rules |
| `src/lab3/part1/verify.py`, `sweep.py`, `timing.py`, `evaluate.py` | steps 3–6 |
| `tests/` | unit tests (`test_scoring.py`, `test_humaneval.py`, `test_sampler.py`) |
| `results/part1/` | the saved outputs of every run: `parent/`, `verify.json`, `sweep/`, `timing/`, `evaluation/` |

Every result file is one JSON line per problem (answer text, extracted answer or code, correctness, tokens, passes) plus a
`_summary.json` with the configuration, run time and aggregate metrics.

## Part 2

Four readouts on Qwen3-0.6B. The data, R0, R2, the trainer and the calibration are ready; R1 and R3 are to be added.
Run `notebooks/lab3-part2.ipynb` on a T4 or larger GPU; the settings are in `config.yaml` → `part2`, the metrics go to W&B.

| path | contents |
|---|---|
| `data/part2/*.jsonl.gz` | the fixed items with their option lists: train 10,143, val 1,127, and four test sets |
| `src/lab3/part2/data.py` | builds, saves, loads and checks the items |
| `src/lab3/part2/readouts.py` | backbone with LoRA, the `Readout` interface, R0 (letters), R2 (pointer head) |
| `src/lab3/part2/train.py` | one epoch of training with GradScaler and the gradient checks |
| `src/lab3/part2/predict.py` | raw logits of every item, also with reversed options |
| `src/lab3/part2/calibrate.py` | temperature, calibration error, reliability diagram |

### Adding R1 and R3
Subclass `Readout` and define `encode()` (token ids, positions to read, `n_logits`) and `score()` (raw logits).
- R1: override `inputs()` to return the 4D mask.
- R3: override `inputs()` to return the block mask and `position_ids`, and `loss()` for binary cross-entropy. Set
  `link = "sigmoid"` and return `z_yes - z_no`: one logit per option for a Choice, one logit for a Noul.

Use the same `batch_size`, seed and learning rates as R2. Only `micro_batch` may differ.

### Choices made on validation items
R0 asks "Reply with one letter only.": on 124 validation Choices the letters got 0.99 of the probability mass, against 0.33
with "Answer with the letter of the correct option only.".

`head_lr` = 2e-4 was chosen on 100 R2 steps (seed 42, H100); R1 and R3 must use it too:

| head_lr | loss, first 20 steps | loss, last 20 steps | max loss | skipped |
|---|---|---|---|---|
| 1e-3 | 1.50 | 0.55 | 3.37 | 0 |
| 2e-4 | 1.46 | 0.48 | 2.07 | 0 |
| 5e-5 | 1.57 | 0.52 | 2.23 | 0 |

### R0 and R2 results
One R2 epoch (634 steps, 5.1M trainable parameters) took 4–5 min on one H100 with 2.0 GB peak memory; the loss went
from about 1.03 to 0.31 / 0.28 (first and last 50 steps, seeds 42 / 43). The test results below are for seed 42.

| split | R0 accuracy | R2 accuracy | R0 ECE, raw → scaled | R2 ECE, raw → scaled |
|---|---|---|---|---|
| test_seen | 0.742 | 0.969 | 0.104 → 0.026 | 0.011 → 0.008 |
| test_held_out | 0.629 | 0.835 | 0.194 → 0.096 | 0.106 → 0.078 |
| test_typed, Choices | 0.362 | 0.620 | 0.443 → 0.361 | 0.118 → 0.077 |
| test_typed, Nouls | 0.557 | 0.730 | 0.277 → 0.074 | 0.050 → 0.029 |
| test_uareviews | 0.707 | 0.721 | 0.190 → 0.133 | 0.041 → 0.068 |

Temperatures from validation: R0 1.55 (Choices) and 7.99 (Nouls), R2 1.32 and 1.62. Flip rate with reversed options:
R0 0.301 (seen) and 0.385 (held-out), R2 0.013 and 0.066; it is not yet computed in the notebook.
