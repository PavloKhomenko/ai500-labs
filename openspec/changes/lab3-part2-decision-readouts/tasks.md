## 1. Setup and data

- [x] 1.1 Add `peft` and `wandb` to pyproject.toml, update uv.lock, fill the `part2` section of config.yaml
- [x] 1.2 Implement the items, option lists and splits with their checks
- [x] 1.3 Build the items and save them to `lab-3/data/part2/`

## 2. Readouts

- [x] 2.1 Implement the backbone with LoRA and the readout interface
- [x] 2.2 Implement R0 and check which token follows its prompt on validation items
- [x] 2.3 Implement R2 and check the scale of its initial logits
- [x] 2.4 Check that a padded batch gives the same logits as single items

## 3. Training

- [x] 3.1 Implement the trainer with GradScaler and gradient checks
- [x] 3.2 Run a few R2 steps on the real model, save and reload the result

## 4. Predictions and calibration

- [x] 4.1 Implement predictions with raw logits and reversed options
- [x] 4.2 Implement temperature, calibration error and reliability diagram for both links
- [x] 4.3 Check the temperature on synthetic logits with a known answer

## 5. Notebook and docs

- [x] 5.1 Write the notebook
- [x] 5.2 Describe Part 2 in lab-3/README.md

## 6. GPU runs (Kaggle, by the user)

- [ ] 6.0 Compare head learning rates for 100 steps on a T4 and fix `head_lr`
- [ ] 6.1 Train R2 for one epoch on a T4
- [ ] 6.2 Register the predictions in PREDICTIONS.md before any test run
- [ ] 6.3 Run R0 and R2 on the test sets, normal and reversed, and calibrate them
