## Why

Part 2 of Assignment 3 compares four readouts (R0-R3) on one backbone, so the data, the trainer and the output format must be shared. None of it exists yet, and the work on R1 and R3 is blocked until it does.

## What Changes

- Fixed BANKING77, Typed Decisions and UAReviews items with saved option lists and splits
- A readout interface, with R0 (option-letter logits) and R2 (pointer head) implemented on it
- A shared LoRA trainer with fp16, GradScaler and gradient checks
- A prediction file with raw option logits, in the normal and the reversed option order
- Temperature fitting, expected calibration error and reliability diagrams for all four readouts
- A notebook that runs the steps and tracks them in W&B

Not included: R1 and R3 with their masks and tests, flip-rate analysis, the summary table and the report text.

## Capabilities

### New Capabilities
- `decision-readouts`: data protocol, readouts R0 and R2, shared training, predictions and calibration for Part 2 of lab 3

### Modified Capabilities

## Impact

- New code in `lab-3/src/lab3/part2/`, a notebook in `lab-3/notebooks/`, data files in `lab-3/data/part2/`
- `lab-3/config.yaml` (`part2` section), `lab-3/pyproject.toml` and `uv.lock` (adds `peft` and `wandb`)
- Part 1 code is not touched; nothing is imported from lab-1 or lab-2
