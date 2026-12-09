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
Known before: R0 letters get 0.99 of the mass on validation Choices; R2 one-epoch training loss 1.03 → 0.31 / 0.28.
R1 and R3 not yet run.

1. Flip rate with reversed options (BANKING77 test): R0 (15–25%) > R2 (5–10%) > R1 (< 2%).
2. Accuracy on held-out intents: R2 ≈ R1 (75–85%) > R3 (70–80%) > R0 (40–55%).
   Trained readouts 5–10 points higher on seen intents than on held-out ones.
