"""Fixed evaluation sets of Part 1 and the chat prompts shared by both models.

GSM8K: `n_problems` test problems drawn once with the seed; their dataset indices are saved to
`data/gsm8k_sample.json` (committed) and every later run loads that file, so all configurations see the same problems.
The timing runs use the first `timing.n_problems` of the sample. HumanEval: all 164 problems.
"""
import json
import random
from pathlib import Path

from .scoring import gold_answer

LAB = Path(__file__).parents[3]
SAMPLE_FILE = LAB / "data" / "gsm8k_sample.json"


def build_gsm8k_sample(cfg, seed):
    """Draw the sample once and save its indices; refuses to overwrite an existing sample."""
    from datasets import load_dataset

    if SAMPLE_FILE.exists():
        raise FileExistsError(f"{SAMPLE_FILE} exists: the sample is fixed, load it with load_gsm8k()")
    test = load_dataset(cfg["gsm8k"]["dataset"], cfg["gsm8k"]["config"], split="test")
    idx = random.Random(seed).sample(range(len(test)), cfg["gsm8k"]["n_problems"])
    SAMPLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_FILE.write_text(json.dumps({"dataset": cfg["gsm8k"]["dataset"], "split": "test", "seed": seed,
                                       "n_test": len(test), "indices": idx}, indent=1))
    return idx


def load_gsm8k(cfg, n=None):
    """The fixed sample as [{'id', 'question', 'gold'}], in sample order; n keeps the first n (timing)."""
    from datasets import load_dataset

    meta = json.loads(SAMPLE_FILE.read_text())
    test = load_dataset(cfg["gsm8k"]["dataset"], cfg["gsm8k"]["config"], split="test")
    assert len(test) == meta["n_test"], "the GSM8K test split changed since the sample was drawn"
    rows = [{"id": i, "question": test[i]["question"], "gold": gold_answer(test[i]["answer"])}
            for i in meta["indices"][:n]]
    assert all(r["gold"] is not None for r in rows)
    return rows


def load_humaneval(cfg):
    """All HumanEval problems as [{'task_id', 'prompt', 'entry_point', 'test', 'canonical_solution'}]."""
    from datasets import load_dataset

    ds = load_dataset(cfg["humaneval"]["dataset"], split="test")
    return [{k: ex[k] for k in ("task_id", "prompt", "entry_point", "test", "canonical_solution")} for ex in ds]


def gsm8k_messages(cfg, question):
    return [{"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": question + cfg["gsm8k"]["instruction"]}]


def humaneval_messages(cfg, prompt):
    return [{"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": cfg["humaneval"]["instruction"] + "\n\n```python\n" + prompt + "```"}]
