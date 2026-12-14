# Part 1: Fast-dLLM v2 1.5B against its autoregressive parent

**Author of Part 1:** _Dariia Zadorozhna_ · **Branch:** `lab3-part1` · All numbers below are produced by
`bash lab-3/scripts/part1.sh evaluate` from the files in `lab-3/results/part1/`.

## 1. Models, data and setup

| | parent | diffusion model |
|---|---|---|
| model | `Qwen/Qwen2.5-1.5B-Instruct` | `Efficient-Large-Model/Fast_dLLM_v2_1.5B` |
| architecture | decoder-only transformer, causal | same transformer, block diffusion (blocks of 32, sub-blocks of 8), block-causal mask |
| how obtained | — | fine-tuned from the parent into a block diffusion model by the Fast-dLLM v2 authors |
| parameters (total / trainable) | 1.54B / 0 (inference only) | 1.54B / 0 (inference only) |
| licence | Apache-2.0 | Apache-2.0 (`trust_remote_code`) |
| precision | fp16 | fp16 |

The default models were used: both fit on one T4 together (~3.1 GB each), which the timing run needs.

**Hardware.** Kaggle, one NVIDIA Tesla T4 (16 GB) for every run; torch 2.11.0+cu130, transformers 4.53.1
(the remote code of Fast-dLLM v2 is written for 4.53). The CPU tests run locally.

**Data.**
- GSM8K: 300 problems drawn once from the 1,319 test problems with seed 42; the indices are saved in
  `data/gsm8k_sample.json` and used by every configuration.
- HumanEval: all 164 problems, scored with the official harness (`openai/human-eval`, commit `b9453e8`)
  in a subprocess with a 3 s timeout.

**Prompting and scoring (identical for both models).**
- Same chat template text and token ids for both tokenizers (checked by `check_same_prompt`), system prompt
  "You are a helpful assistant.", GSM8K instruction "Please reason step by step, and put your final answer
  within \boxed{}."
- Greedy decoding. The parent's `generation_config` sets `repetition_penalty=1.1`, `temperature=0.7`,
  `top_p=0.8`, `top_k=20`; all are overridden so the parent is plain greedy.
- Every answer is cut at 512 tokens. Extraction: the content of `\boxed{}`, otherwise the last number;
  compared as numbers after removing thousands separators, currency signs and units (`scoring.py`,
  unit-tested). HumanEval: the first fenced Python block, otherwise the whole answer.
- Five prompts were checked by hand for broken output before the runs; none were broken.

**Hyperparameters.** `max_new_tokens=512`, `block_size=32`, `small_block_size=8`, `use_block_cache=False`,
temperature 0, sweep batch size 16, seed 42 (random rule: one `torch.Generator` per problem with seed
`42·100000 + problem id`). All in `config.yaml`.

**Run times (T4).**

| run | time |
|---|---|
| parent, GSM8K 300 / HumanEval 164 (batch 16) | 6.0 min / 3.1 min |
| step 3 tests (`verify`) | 11 min (checks 1–4: 152 s, 395 s, 44 s, 58 s) |
| sweep: 12 GSM8K configurations + 2 HumanEval (batch 16) | 84 min in total (3.3–12.7 min each) |
| timing: 9 rows on 48 problems | 35 min |

## 2. The batched sampler and its tests (steps 2–3)

`src/lab3/part1/sampler.py` re-implements the reference `generate` of Fast-dLLM v2 for a batch: every row
has its own position ids, cache length and stopping condition; finished rows are removed from the batch.
The four rules (threshold τ, low-confidence k, margin k, random k) act on the masked positions of the
current sub-block of each row separately. CPU unit tests (`tests/test_sampler.py`, a 2-layer model with
the real Fast-dLLM v2 code) check the reference match and batch = one-by-one for all four rules.

On the T4 (`results/part1/verify.json`):

| check | result |
|---|---|
| τ = 0.9, batch 1, vs `model.generate(threshold=0.9, small_block_size=8, use_block_cache=False, temperature=0)` | **20 / 20** identical token for token |
| low-confidence k = 1 vs τ = 1.0 | **20 / 20** identical (tokens and number of passes) |
| τ = 0.9, batch of 8 vs one by one | 7 / 8 identical tokens, **8 / 8** same answers |
| random k = 2, batch of 8 vs one by one | 5 / 8 identical tokens, **8 / 8** same answers |

The one τ = 0.9 divergence (problem 457) starts at pass 21, position 148: the top-1 probability was
0.8994 alone and 0.9004 in the batch — two neighbouring fp16 values on either side of τ. Its distance to τ
is **0.00059**, against a median of 0.098 over all 2,241 commits, so it is a near-tie (< 0.02) caused by
fp16 kernels changing with the batch shape, not by the sampler. The token itself is the same (top-1 margin
0.81); only the pass in which it is committed changes, and the final answer (45) is the same.

## 3. Pre-registered predictions and results

Predictions were committed in `PREDICTIONS.md` (commit `b9750bb`) before the sweep was run.

| prediction | measured |
|---|---|
| GSM8K at τ = 0.9: ~71% (64–77%) | **67.0%** [61.5, 72.1] — inside the range, 4 points lower |
| τ = 1.0 slightly below the parent, ~72% | **69.3%** vs 74.7% |
| k = 4 ranking: margin ≈ low-confidence > random | **margin 46.3 ≈ low-confidence 46.7 > random 32.3** — ranking correct |
| k = 4 levels: ~63 / ~62 / ~50 | 46.3 / 46.7 / 32.3 — about 15 points too optimistic |
| confidence − random gap at k = 4: ~12 points, much smaller than LLaDA's | **14.3 points** — correct |

The ranking and the size of the gap were right; the cost of committing four tokens per pass was
underestimated.

## 4. Main results

Δ is the paired difference to the parent on the same problems (paired bootstrap, 10,000 resamples);
p is the exact McNemar test. Accuracy intervals are Wilson 95%. "Tokens/pass" is per row: answer tokens up
to the first `<|im_end|>` divided by the passes in which the row was unfinished, prefill included.

| configuration | GSM8K % [95% CI] | Δ vs parent, pts [95% CI] | p | HumanEval pass@1 % | tokens/pass | mean tokens | cut/empty % | published (Table 1) |
|---|---|---|---|---|---|---|---|---|
| **parent** | **74.7** [69.5, 79.3] | — | — | **59.1** | 1.00 | 304 | 3.0 | GSM8K 57.0 |
| τ = 1.0 | 69.3 [63.9, 74.3] | −5.3 [−11.0, +0.3] | 0.085 | 40.9 | 0.99 | 294 | 1.7 | GSM8K 62.0 |
| τ = 0.9 | 67.0 [61.5, 72.1] | −7.7 [−13.3, −1.7] | 0.014 | 39.0 | 2.69 | 294 | 1.7 | |
| τ = 0.8 | 66.3 [60.8, 71.4] | −8.3 [−14.3, −2.3] | 0.011 | | 3.08 | 298 | 2.3 | |
| τ = 0.7 | 63.0 [57.4, 68.3] | −11.7 [−18.0, −5.3] | <0.001 | | 3.43 | 294 | 1.3 | |
| τ = 0.5 | 53.7 [48.0, 59.2] | −21.0 [−27.3, −14.7] | <0.001 | | 4.06 | 292 | 1.7 | |
| low-confidence k = 2 | 61.0 [55.4, 66.3] | −13.7 [−19.3, −8.3] | <0.001 | | 1.85 | 291 | 3.0 | |
| low-confidence k = 4 | 46.7 [41.1, 52.3] | −28.0 [−34.7, −21.3] | <0.001 | | 3.45 | 296 | 9.0 | |
| margin k = 2 | 62.3 [56.7, 67.6] | −12.3 [−18.0, −6.7] | <0.001 | | 1.85 | 291 | 1.7 | |
| margin k = 4 | 46.3 [40.8, 52.0] | −28.3 [−34.7, −21.7] | <0.001 | | 3.46 | 302 | 7.0 | |
| random k = 1 | 59.0 [53.4, 64.4] | −15.7 [−21.7, −9.7] | <0.001 | | 0.99 | 298 | 2.0 | |
| random k = 2 | 51.7 [46.0, 57.3] | −23.0 [−29.0, −17.0] | <0.001 | | 1.85 | 302 | 3.3 | |
| random k = 4 | 32.3 [27.3, 37.8] | −42.3 [−48.3, −36.3] | <0.001 | | 3.44 | 325 | 20.7 | |

HumanEval differences to the parent: τ = 1.0 −18.3 [−26.2, −10.4], τ = 0.9 −20.1 [−28.0, −12.2], both p < 0.001.

**Against the published values.** Table 1 of Fast-dLLM v2 puts the diffusion model above Qwen2.5-1.5B on
GSM8K (62.0 vs 57.0). With our protocol the ordering is reversed (69.3 vs 74.7), although the difference
at one token per step is not significant (p = 0.085). Both of our numbers are higher than the published
ones, so the protocols clearly differ (prompt, extraction, length limit); only the ordering is comparable.

![GSM8K accuracy against tokens per pass](../results/part1/evaluation/accuracy_vs_tokens_per_pass.png)

## 5. Speed (step 5)

48 GSM8K problems (the first 48 of the sample), the same batch order for every row, both models loaded at
once, one warm-up generation per model, `torch.cuda.synchronize()` around every timed batch. Tesla T4.
The fixed-k row is margin k = 2, the most accurate fixed-k configuration of the sweep.

| configuration | batch | tokens/s | calls / token | ms / call | speedup | = calls ratio | × time-per-call ratio |
|---|---|---|---|---|---|---|---|
| parent | 1 | 28.2 | 1.003 | 35.3 | 1.00 | | |
| τ = 1.0 | 1 | 25.1 | 1.007 | 39.6 | **0.89** | 1.00 | 0.892 |
| τ = 0.9 | 1 | 68.9 | 0.365 | 39.8 | **2.44** | 2.75 | 0.887 |
| τ = 0.7 | 1 | 87.6 | 0.285 | 40.1 | **3.10** | 3.53 | 0.880 |
| margin k = 2 | 1 | 46.2 | 0.539 | 40.2 | 1.64 | 1.86 | 0.879 |
| parent | 4 | 75.3 | 0.316 | 42.0 | 1.00 | | |
| τ = 0.9 | 4 | 208.1 | 0.116 | 41.4 | **2.76** | 2.72 | 1.015 |
| parent | 16 | 229.2 | 0.099 | 44.1 | 1.00 | | |
| τ = 0.9 | 16 | 319.2 | 0.033 | 93.8 | **1.39** | 2.96 | 0.471 |

The published 2.6-fold gain of τ = 0.9 over τ = 1 (39.1 → 101.7 tokens/s) is reproduced in ratio: on the
T4 at batch 1 it is 68.9 / 25.1 = **2.74×**. The absolute speeds are not comparable, since the paper does
not name the GPU or batch size.

![accuracy against speed at batch 1](../results/part1/evaluation/accuracy_vs_speed.png)

![speedup against batch size](../results/part1/evaluation/speedup_vs_batch.png)

## 6. Answers to the questions

**Below which τ does accuracy fall below the parent's, and above which τ is diffusion slower?**
- By the paired tests, accuracy is significantly below the parent at τ = 0.9 and every smaller τ
  (Δ = −7.7 points [−13.3, −1.7], p = 0.014). At τ = 1.0 the difference (−5.3 [−11.0, +0.3], p = 0.085) is
  not significant at the 5% level. The boundary therefore lies between τ = 1.0 and τ = 0.9.
- At batch size 1, τ = 1.0 is slower than the parent (0.89×) and τ = 0.9 is faster (2.44×), so the speed
  boundary is also between 0.9 and 1.0. At τ = 1.0 the diffusion model needs as many calls as the parent
  (calls ratio 1.00) but each call is 12% more expensive (32 positions instead of 1); it becomes faster as
  soon as it commits more than about 1/0.89 ≈ 1.13 tokens per pass.
- Consequence: on our protocol no τ is both faster than the parent and statistically as accurate. τ = 0.9
  trades 7.7 points for a 2.4× speedup; τ = 0.7 trades 11.7 points for 3.1×.

**Confidence order against random order.**

| k | best confidence rule | random | gap, pts [95% CI] | McNemar p |
|---|---|---|---|---|
| 1 | 69.3 (τ = 1.0 = low-confidence k = 1) | 59.0 | +10.3 [+5.0, +16.0] | <0.001 |
| 2 | 62.3 (margin) | 51.7 | +10.7 [+5.0, +16.3] | <0.001 |
| 4 | 46.7 (low-confidence) | 32.3 | +14.3 [+8.0, +20.7] | <0.001 |

The gap is significant at every k and grows with k, but at k = 1 it is 10 points against LLaDA 8B Base's
49 (70.0 vs 21.3). Our interpretation: in Fast-dLLM v2 random order can only shuffle positions within an
8-token sub-block, while blocks are still produced left to right with an exact cache, so the decoding stays
close to autoregressive; LLaDA chooses positions anywhere on a 256-token canvas. The damage of random order
shows up instead when it is combined with several tokens per pass: at k = 4 random produces repetition loops
and 20.7% of its answers hit the 512-token limit (vs 7–9% for the confidence rules).

Margin and low-confidence are indistinguishable (61.0 vs 62.3 at k = 2, 46.7 vs 46.3 at k = 4). Both are
dominated by the threshold rule: τ = 0.7 commits more tokens per pass than margin k = 2 (3.43 vs 1.85) and
is at least as accurate (63.0 vs 62.3), because it commits many tokens where the model is sure and one
where it is not, whereas a fixed k is forced to commit k tokens even in uncertain places.

**How does the speedup change with the batch size, and why?** For τ = 0.9 it goes 2.44× (batch 1) →
2.76× (batch 4) → 1.39× (batch 16). The calls ratio stays almost constant (2.75, 2.72, 2.96): the diffusion
model always needs about a third of the parent's calls per answer token. The whole change comes from the
time per call:
- At batch 1 and 4 a call of either model costs about the same (35–42 ms), even though the diffusion model
  processes 32× more positions per row. At this size the T4 is limited by reading the weights and by
  launch overhead, not by arithmetic, so extra positions are almost free (time-per-call ratio 0.89 and 1.02).
- At batch 16 the diffusion call processes 16 × 32 = 512 positions and takes 93.8 ms against the parent's
  44.1 ms (ratio 0.47): the GPU is now limited by arithmetic, and the cost grows with the number of positions.
  This halves the speedup.

The calls ratio rises slightly at batch 16 because the parent's batch keeps running until its longest
answer finishes (0.099 calls per token × 16 ≈ 1.6 calls per token per row), whereas our sampler removes
finished rows from the batch.

## 7. Failure cases and negative results

- **The diffusion model is worse than its parent on both benchmarks with our protocol**, by 5.3 points on
  GSM8K at one token per step (not significant) and by 18.3 points on HumanEval (significant), which
  contradicts the ordering in Table 1 of the paper.
- **HumanEval answers are longer and wrong for logical reasons, not because of extraction:** mean 251
  tokens vs 187 for the parent; the failed solutions are syntactically valid code with wrong logic (e.g.
  HumanEval/3, which subtracts negative deposits instead of adding them).
- **Reasoning errors at τ = 0.9.** 52 problems are solved by the parent and not by τ = 0.9, 29 the other
  way round. Example, problem 407: the model writes a correct plan but computes 6,000 − 2,000 = 4,000
  steps for the jog instead of 2,000.
- **Repetition loops.** random k = 4 cuts 62 of 300 answers at 512 tokens, typically repeating one word
  ("amounts, amounts, amounts, …").
- **A mislabelled GSM8K problem.** In problem 1309 the official gold answer is 2280, but the correct sum
  is 2180, which the parent and τ = 1.0, 0.9 and 0.7 output. We keep the official gold, so these
  configurations lose the problem, while τ = 0.8 and 0.5 score it by making an arithmetic error that
  happens to give 2280. The effect is one problem (0.3 points) per configuration.
- **Accuracy on the 48 timed problems** (parent 77%, τ = 0.9 71%) is only a sanity check; the reported
  accuracies are the 300-problem values.
- **Deviation from the reference code.** When the prompt length is exactly 32 tokens, the reference
  `generate` does not prefill the prompt (the model never sees it). Our sampler prefills in this case. No
  prompt in our data has this length (the shortest GSM8K prompt has 60 tokens, HumanEval 76), so the
  deviation does not affect any result.

## 8. Reproduction

```bash
bash lab-3/scripts/part1.sh setup
bash lab-3/scripts/part1.sh parent gsm8k
bash lab-3/scripts/part1.sh parent humaneval
bash lab-3/scripts/part1.sh verify
bash lab-3/scripts/part1.sh sweep
bash lab-3/scripts/part1.sh timing
bash lab-3/scripts/part1.sh evaluate
```

Tests: `uv run pytest` in `lab-3/` (16 pass; the HumanEval harness test is skipped without the harness).
