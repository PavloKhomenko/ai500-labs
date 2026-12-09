# Part 1: pre-registered predictions

Written before the accuracy sweep (step 4); the commit time of this file is the registration time.
The predictions below were drafted with Claude (AI assistant) and are disclosed as such.

## What was known before writing them
- Parent Qwen2.5-1.5B-Instruct on our 300 GSM8K problems: 74.7%.
- Step 3 checks: threshold τ = 0.9 was right on 16 of the first 20 problems (17 counting the mislabelled problem 1309);
  random k = 2 gave 2 wrong answers on 8 problems where τ = 0.9 was right.

## 1. GSM8K accuracy at τ = 0.9: about 71% (64–77%)
The diffusion model at one token per pass (τ = 1.0) will be slightly below the parent, about 72%, because it was retrained
to fill tokens out of order. τ = 0.9 loses only 1–2 more points: it commits several tokens at once only where the model
is almost certain, so tokens chosen together rarely conflict.

## 2. Fixed-k rules at k = 4: margin ≈ low-confidence > random
- Margin (about 63%) and low-confidence (about 62%) will be practically tied: both pick the positions the model is most
  sure about, which are usually the same ones.
- Both will be about 8–10 points below τ = 0.9, because k = 4 forces half of each 8-position sub-block per pass, even
  where the model is unsure.
- Random (about 50%) will be clearly worse, but the gap (about 12 points) will be much smaller than LLaDA's 70.0 vs 21.3:
  Fast-dLLM v2 still writes left to right block by block, so random order can only shuffle 8 neighbouring positions.

# Part 2: pre-registered predictions

Written before any test run (notebook step 7); the commit time of this section is the registration time.
The predictions below were drafted with Claude (AI assistant) and are disclosed as such.

## What was known before writing them
- R0 on 1,127 validation items: with "Reply with one letter only." the answer letters get 0.99 of the probability mass on
  Choices.
- R2, one epoch on 10,143 training items (head_lr 2e-4, chosen over 1e-3 and 5e-5 on 100 steps): training loss from
  about 1.03 (first 50 steps) to 0.31 / 0.28 (last 50 steps, seeds 42 / 43), no skipped steps.
- R1 and R3 are not implemented yet; nothing about them has been run.

## 1. Flip rate under reversed options (BANKING77 test): R0 > R2 > R1
- R0 will flip most often (about 15–25% of items): a 0.6B model reading letters keeps a position and letter bias, and
  reversing the list moves every option to another letter.
- R2 will flip much less (about 5–10%): it reads the option at its closing token, so it is tied to the content rather than
  a letter, but each option still sees the options before it, so the order leaks in.
- R1 will flip least (under 2%): with the 4D mask the options do not see each other, so only the position of each option
  in the sequence can still change its logit.

## 2. Accuracy on the held-out intents: R2 ≈ R1 > R3 > R0
- R2 and R1 (about 75–85%) will be within a few points of each other: both learned to compare an option's text with the
  query on the 60 seen intents, and the held-out intents are worded the same way.
- R3 (about 70–80%) will be a little lower: it scores every option on its own with yes / no, so it cannot compare
  similar options directly, and its sigmoid scores are not trained to be comparable across options.
- R0 (about 40–55%) will be lowest by a wide margin: it is not trained, and 8 similar banking intents are hard for a 0.6B
  model zero-shot.
- On the seen intents all trained readouts will be about 5–10 points higher than on the held-out ones.
