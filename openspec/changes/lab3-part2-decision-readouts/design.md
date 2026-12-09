## Context

Runs happen in a Kaggle notebook on a T4 (fp16, no bf16). `transformers` is pinned to 4.53.1 by Part 1. One person writes the shared code first, a second person adds R1 and R3 on top of it. See proposal.md for the motivation.

## Goals / Non-Goals

**Goals:** R1 and R3 can be added as two classes without changing the trainer, the predictor or the calibration.

**Non-Goals:** a CLI, pytest files, hyperparameter search, model selection during the epoch.

## Decisions

- **Classes used from a notebook.** Required checks are methods called from the notebook. Alternative: the script and pytest layout of Part 1; rejected, the author runs everything from notebooks.
- **Item format.** `{id, case_id, source, type, state, question, options: [{name, description}], gold}`. Name and description stay separate because R3 asks a Noul as one question while R0-R2 list two options.
- **The readout owns encoding, collation, scoring and the per-item loss; the trainer owns the order of the items.** R1 and R3 need their own masks, position ids and (R3) a different loss. The order must not depend on the readout, so there is no length bucketing across steps. Items are sorted by length only inside one optimizer step.
- **Raw logits are saved, not probabilities.** The temperature divides the logits before normalisation, and for R3 it divides `z_yes - z_no` before the sigmoid. Each row names its link: `softmax` (R0-R2) or `sigmoid` (R3).
- **Own training loop instead of HF Trainer.** The loss, the fixed order and the gradient check at specific non-skipped steps are all custom.
- **The order of yes and no in a Noul is random with the seed**, as for Choices, so that R1 and R2 cannot learn the position.
- **Second seed** changes the head and LoRA initialisation and the item order, never the option lists or the splits.

## Risks / Trade-offs

- [The R2 bias b_k adds the same value to every option, so its gradient under cross-entropy is zero up to rounding] → the gradient check covers the weight matrices and reports biases separately
- [GradScaler may skip different steps for different readouts] → low initial scale; the number of skipped steps is saved with every run
- [Few Noul validation items, so their temperature is noisy] → save the number of items next to the temperature
- [R0 needs no training and could be run on the test sets before the predictions are registered] → the notebook stops before the test section until PREDICTIONS.md has a Part 2 section
