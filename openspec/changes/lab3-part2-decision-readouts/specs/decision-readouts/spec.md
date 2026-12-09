## Purpose

Defines the shared protocol that makes the four decision readouts of lab 3 comparable: the same items, training order, output format and calibration procedure.

## ADDED Requirements

### Requirement: Fixed items and option lists
The system SHALL build every item once from a seed, save it to disk before training, and load the saved files afterwards.

#### Scenario: Building twice
- **WHEN** the items are built twice with the same seed
- **THEN** both builds are identical

#### Scenario: Files already exist
- **WHEN** a build is requested and saved items exist
- **THEN** the system refuses to overwrite them

### Requirement: Held-out intents stay unseen
No option of a training or validation item SHALL be one of the 17 held-out BANKING77 intents.

#### Scenario: Exact-match check
- **WHEN** the option names of all training and validation items are compared with the held-out names
- **THEN** there is no match

#### Scenario: Test distractors
- **WHEN** a BANKING77 test item is built
- **THEN** its seven distractors come from the same group (seen or held-out) as its gold intent

### Requirement: Validation split by case
Typed Decisions questions of one case SHALL all be in training or all in validation.

#### Scenario: No shared case
- **WHEN** the case ids of both splits are compared
- **THEN** they are disjoint

### Requirement: Identical training protocol
Every trained readout SHALL see the same items in the same order with the same number of steps for a given seed.

#### Scenario: Different micro-batch
- **WHEN** two readouts use different micro-batch sizes
- **THEN** every optimizer step still contains the same items

### Requirement: Gradients reach the trainable weights
Training SHALL stop with an error if a lora_B or head weight matrix has a zero or non-finite gradient at the first step that is not skipped, or a lora_A matrix at the next one.

#### Scenario: Broken gradient
- **WHEN** a head weight matrix receives no gradient at the first non-skipped step
- **THEN** training stops and names the matrix

### Requirement: Predictions keep raw logits
The system SHALL save for every item the option names in the order shown, the gold index, the raw logits and the number of prefill tokens.

#### Scenario: Reversed options
- **WHEN** predictions are made with reversed options
- **THEN** the saved option names and gold index follow the reversed order

#### Scenario: Letter mass of R0
- **WHEN** R0 is evaluated
- **THEN** every row also has the probability mass on its answer tokens

### Requirement: Calibration
The system SHALL fit one temperature per readout and question type on validation items by negative log-likelihood, and report the calibration error with 15 equal-width bins before and after it.

#### Scenario: Known temperature
- **WHEN** labels are sampled from logits divided by a known temperature
- **THEN** the fitted temperature is close to it

#### Scenario: Transfer to UAReviews
- **WHEN** UAReviews predictions are calibrated
- **THEN** the temperature fitted on the BANKING77 validation items is used
