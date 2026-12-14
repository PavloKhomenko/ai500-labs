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
| 3 | `part1.sh verify` | sampler tests on the GPU: τ = 0.9 vs `model.generate` (20 problems), low-confidence k = 1 vs τ = 1.0, batch of 8 vs one by one (threshold and random) | 11 min |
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

## Part 2: decision readouts on Qwen3-0.6B

We turn one small decoder into a decision model in four ways (R0–R3) and compare them on the same data and training
budget. Settings: `config.yaml` → `part2`. Code: `src/lab3/part2/`. Results: `results/part2/`. Every run is logged to the
W&B project `ai500-lab3-part2`.

### 1. Model
- **Backbone:** `Qwen/Qwen3-0.6B` at revision `c1899de`, 0.6B parameters: 28 layers, hidden size 1024, 16 query / 8
  key-value heads, vocabulary 151,936, tied input and output embeddings.
- **Precision:** frozen in fp16 with SDPA attention.
- **Trainable part:** LoRA adapters in fp32 (R1–R3) plus a small fp32 head (R1, R2). The embeddings and LM head stay
  frozen

### 2. Data
Every question becomes one item: `state` (the input text), `question`, `options` (name and optional description) and `gold`.
The option order is drawn with a fixed seed. The items are built once (`data.py`) and stored in `data/part2/*.jsonl.gz`,
so every run uses the same option lists.

| split | items | contents |
|---|---|---|
| train | 10,143 | BANKING77, 60 seen intents (6,903; K = 8) + Typed Decisions train (1,618 Choices, 1,622 Nouls) |
| val | 1,127 | 10% of the training cases, split by case: 767 BANKING77 + 360 Typed Decisions. Used for the temperatures |
| test_seen | 2,400 | BANKING77 test, seen intents; distractors from the other seen intents |
| test_held_out | 680 | BANKING77 test, the 17 held-out intents; distractors from the other held-out intents |
| test_typed | 1,200 | 400 Typed Decisions cases: 600 Choices (K = 4–5), 600 Nouls (yes/no) |
| test_uareviews | 1,737 | Ukrainian reviews with the 5 categories as options (64% "Gratitude") |

`DecisionData.check` asserts three things:
- no held-out intent name is an option of any training or validation item;
- train/val share no case or text with each other or with any test set;
- every test set uses only its own intent pool.

### 3. The four readouts
R1–R3 share a prompt that begins `<|im_start|>user\n{state}\n\n{question}\n`. R0 uses the chat template with thinking
turned off.

| | input | attention | score of option k | head |
|---|---|---|---|---|
| **R0** letters | options listed as `A. …`, `B. …`, then "Reply with one letter only." | causal | logit of the letter token at the answer position (`yes`/`no` for a Noul) | none (zero-shot) |
| **R1** markers | `<\|box_start\|>` + option text, for every option | causal state, **bidirectional option block** (explicit 4D mask) | `z_k = wᵀh` at the marker before option k | `w`: 1024 → 1, no bias |
| **R2** pointer | `<\|box_start\|>` option `<\|box_end\|>` …, then a decision token | causal | `(W_q h_q + b_q)ᵀ(W_k h_k + b_k) / √256`; `h_q` at the decision token, `h_k` at the closing marker of option k | two 1024 → 256 projections |
| **R3** yes/no | one question per option, "Is the answer {option}? Reply with yes or no only, in lowercase.", all packed after one shared state | each question sees the state and itself (4D block mask); position ids restart at the end of the state | `z_yes − z_no` at each answer position; `p_k = σ(z)`, `π_k = p_k / Σ p_j` | none (frozen LM-head rows of yes/no) |

A Noul has two options for R0–R2, "yes: {description}" and "no: {description}". For R3 it is a single question, read as
`σ(z)` without renormalising.

### 4. Training recipe
R1, R2 and R3 are trained identically. Only the micro-batch differs, and it does not change the update.

| setting | value |
|---|---|
| LoRA | r = 16, α = 32, dropout 0, on `q_proj, k_proj, v_proj, o_proj` of all 28 layers |
| trainable parameters | R1 4.59M · R2 5.11M · R3 4.59M (LoRA 4.59M + head) |
| data and order | one epoch over the 10,143 training items, the same seeded order for every readout |
| batch | 16 items per optimizer step, so 634 steps; micro-batch 8 (R1, R2) or 4 (R3) |
| optimizer | AdamW, lr 2e-4 for LoRA and the heads, weight decay 0, 5% linear warmup, then cosine to 0 |
| loss | cross-entropy over the K options (R1, R2); binary cross-entropy per option, averaged over the item's options (R3) |
| precision | fp16 autocast, fp32 heads, loss and softmax, GradScaler (initial scale 1024), gradient clipping at 1.0 |
| memory | gradient checkpointing; peak 1.7–2.0 GB on a T4 |
| seeds | 42 for all readouts; 43 for R2 and R3, the two closest in held-out accuracy |
| hardware and time | one Tesla T4: R1 16.3 min, R2 16.8 min, R3 19.7 / 21.4 min |

The head learning rate was chosen on 100 R2 steps from {1e-3, 2e-4, 5e-5}; 2e-4 gave the lowest loss. Heads are
initialised from N(0, 0.01²), not zero. A gradient check at the first two unskipped steps asserts finite, non-zero
gradients in every `lora_B` and head weight, and in every `lora_A` one step later. It passed for every run, and no step
was skipped.

### 6. Results

#### Seed 42
| | R0 letters | R1 markers | R2 pointer | R3 yes/no |
|---|---|---|---|---|
| BANKING77 seen | 0.741 | 0.969 | **0.971** | 0.969 |
| BANKING77 held-out | 0.631 | 0.831 | 0.849 | **0.854** |
| Typed Choices (majority 0.12) | 0.362 | 0.565 | 0.615 | **0.695** |
| Typed Nouls (majority 0.51) | 0.555 | 0.613 | 0.698 | **0.828** |
| UAReviews (majority 0.64) | 0.706 | 0.662 | **0.743** | 0.733 |
| ECE seen, before → after T | 0.105 → 0.031 | 0.013 → 0.006 | 0.012 → 0.006 | 0.037 → 0.018 |
| ECE held-out, before → after T | 0.193 → 0.095 | 0.113 → 0.084 | 0.102 → 0.078 | 0.108 → 0.128 |
| ECE UAReviews, before → after T | 0.190 → 0.133 | 0.096 → 0.190 | 0.037 → 0.114 | 0.093 → 0.067 |
| flip rate seen / held-out | 0.301 / 0.381 | 0.022 / 0.066 | 0.021 / 0.069 | **0 / 0** |
| prefill tokens per decision (BANKING77) | 91 | 61 | 70 | 235 |
| trainable parameters | 0 | 4.59M | 5.11M | 4.59M |
| temperature, Choices / Nouls | 1.55 / 8.01 | 1.40 / 1.19 | 1.40 / 1.36 | 0.70 / 1.59 |

R0 puts 0.995 of the probability mass on the answer tokens, so renormalising over the letters does not hide a problem.

#### Second seed (R2 and R3)
| | R2 s42 | R2 s43 | R3 s42 | R3 s43 |
|---|---|---|---|---|
| BANKING77 seen | 0.971 | 0.967 | 0.969 | 0.972 |
| BANKING77 held-out | 0.849 | 0.851 | 0.854 | 0.841 |
| Typed Choices | 0.615 | 0.658 | 0.695 | 0.655 |
| Typed Nouls | 0.698 | 0.737 | 0.828 | 0.823 |
| UAReviews | 0.743 | 0.688 | 0.733 | 0.691 |
| ECE held-out, before → after T | 0.102 → 0.078 | 0.090 → 0.064 | 0.108 → 0.128 | 0.089 → 0.106 |
| ECE UAReviews, before → after T | 0.037 → 0.114 | 0.045 → 0.142 | 0.093 → 0.067 | 0.106 → 0.084 |
| flip rate seen / held-out | 0.021 / 0.069 | 0.016 / 0.066 | 0 / 0 | 0 / 0.001 |

R2 and R3 swap places on held-out intents between seeds. Over both seeds the means are 0.850 vs 0.848, within one
standard error (about 1.4 points on 680 queries). R3's lead on Typed Nouls and its order invariance hold for both seeds.

#### Training loss (W&B)
R1 and R2 minimise cross-entropy over 4–8 options, and R3 minimises a per-option binary cross-entropy, so the scales are
not comparable across readouts. The panel shows R1 and both R3 seeds; R2 follows R1 closely (1.02 → 0.32 over the
first and last 50 steps, vs 1.35 → 0.36 for R1). All runs settle within the first 100 steps, with no skipped steps.

![train/loss](results/part2/wandb/train_loss.png)

#### Reliability diagrams (W&B)
Each panel shows before and after the temperature. For R2 and R3, seed 43 is on the left and seed 42 on the right.

| | BANKING77 seen | BANKING77 held-out | UAReviews |
|---|---|---|---|
| R0 | ![](results/part2/wandb/R0_seen.png) | ![](results/part2/wandb/R0_held_out.png) | ![](results/part2/wandb/R0_uareviews.png) |
| R1 | ![](results/part2/wandb/R1_seen.png) | ![](results/part2/wandb/R1_held_out.png) | ![](results/part2/wandb/R1_uareviews.png) |
| R2 | ![](results/part2/wandb/R2_seen.png) | ![](results/part2/wandb/R2_held_out.png) | ![](results/part2/wandb/R2_uareviews.png) |
| R3 | ![](results/part2/wandb/R3_seen.png) | ![](results/part2/wandb/R3_held_out.png) | ![](results/part2/wandb/R3_uareviews.png) |

R2 is the best-calibrated readout on BANKING77: ECE 0.006 on seen intents after the temperature, and the lowest held-out
ECE. Its points lie on the diagonal for seen intents, but sit below it at high confidence for held-out intents. R3's
temperature (T = 0.7) sharpens it, which helps on seen intents but pushes the held-out curve further from the diagonal.

### 7. Discussion
**Order invariance.**
- R3 changes no answer when the options are reversed: one flip in 3,080 with seed 43, a near-tie broken by fp16 rounding.
- R1 and R2 flip about 2% (seen) and 7% (held-out), 6–14 times less often than R0 (30% / 38%).
- The pointer head is not order-invariant: the state at an option's closing marker is computed causally from the options
  written before it, and at a position that depends on its rank.
- R1 removes the first cause with its bidirectional block, but not the second. Rotary positions still differ per option,
  so R1 is no more stable than R2.
- R3 asks every question at the same positions with the same context, so it is invariant by construction.

**Seen → held-out intents.** The drops are:

| | R0 | R1 | R2 | R3 |
|---|---|---|---|---|
| drop, points | 11.0 | 13.8 | 12.2 / 11.6 | 11.5 / 13.1 |

(Second numbers are seed 43.) The untrained R0 loses 11.0 points, which reflects the harder held-out distractor pool.
The trained readouts lose about as much or a little more, and none stands out across seeds. R3's held-out accuracy
equals R2's, at 3.4 times the prefill tokens per decision (235 vs 70).

**Temperature transfer.** A temperature fitted on seen English intents does not reliably transfer:
- On held-out intents it helps R0, R1 and R2 (T > 1) but hurts R3 (T < 1).
- On the Ukrainian reviews it hurts R1 and R2 and helps only R0 and R3.
- R2 is best calibrated on UAReviews *before* any temperature (ECE 0.037).

**Pre-registered predictions** (`PREDICTIONS.md`):
- Flip rate R0 > R2 > R1: R0 is worst, but R1 ≈ R2.
- Held-out accuracy R2 ≈ R1 > R3 > R0: R3 was underestimated; it ties with R2, both above R1.
- Seen exceeds held-out by 5–10 points for the trained readouts: the gap is 12–14 points.

**Failure cases.**
- On 4 of the 6 Typed Decisions Noul questions, R1 gives the same answer to all 100 items. It learned the per-question
  prior, not the state.
- All readouts are weak on the rare UAReviews classes, Neutral (0.17–0.46) and Suggestion (0.11–0.32). They mostly answer
  "Gratitude" there and beat the majority share by only 2–10 points.
- The hardest held-out intent is `beneficiary not allowed` (0.30–0.35), usually answered as `failed transfer`.

