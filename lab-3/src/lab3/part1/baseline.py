"""Parent baseline: Qwen2.5-1.5B-Instruct with its key-value cache on the GSM8K sample and on HumanEval.

Greedy decoding with every sampling default of the model's generation_config switched off (it sets
repetition_penalty 1.1, temperature 0.7, top_p 0.8, top_k 20). Rows are left-padded and batched with an
attention mask; generation stops at <|im_end|> or after max_new_tokens.

    python -m lab3.part1.baseline --task gsm8k [--limit 5] [--batch_size 16]
    python -m lab3.part1.baseline --task humaneval
"""
import argparse
import json
import time

import torch

from ..common import load_config, out_dir
from . import data, humaneval, scoring
from .models import IM_END, answer_tokens, check_same_prompt, load_parent, load_tokenizers, prompt_ids


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, pad):
    """One left-padded batch of prompts (token id lists) -> [(answer ids, stopped)] in the same order."""
    width = max(len(p) for p in prompts)
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                         do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                         eos_token_id=IM_END, pad_token_id=pad, use_cache=True)
    return [answer_tokens(gen[row, width:].tolist()) for row in range(len(prompts))]


def generate(model, tok, conversations, max_new_tokens, batch_size):
    """Greedy answers in input order: [{'n_tokens', 'stopped', 'cut', 'passes', 'text'}].

    passes = forward calls while the row was unfinished, the prefill included (the prefill gives the first token).
    """
    prompts = [prompt_ids(tok, m) for m in conversations]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        for i, (answer, stopped) in zip(idx, generate_batch(model, [prompts[i] for i in idx], max_new_tokens,
                                                            tok.pad_token_id)):
            out[i] = {"n_tokens": len(answer), "stopped": stopped,
                      "cut": not stopped and len(answer) >= max_new_tokens,
                      "passes": min(len(answer) + stopped, max_new_tokens),
                      "text": tok.decode(answer, skip_special_tokens=True)}
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return out


def score_gsm8k(problems, answers):
    rows = []
    for q, a in zip(problems, answers, strict=True):
        pred = scoring.extract_answer(a["text"])
        rows.append({"id": q["id"], "gold": q["gold"], "pred": pred,
                     "correct": scoring.is_correct(pred, q["gold"]), **a})
    return rows


def score_humaneval(problems, answers):
    codes = [scoring.extract_code(a["text"]) for a in answers]
    tests = humaneval.run_tests(problems, codes)
    return [{"task_id": q["task_id"], "code": c, "passed": t["passed"], "result": t["result"], **a}
            for q, a, c, t in zip(problems, answers, codes, tests, strict=True)]


def run_gsm8k(cfg, model, tok, limit=None, batch_size=16):
    p = cfg["part1"]
    problems = data.load_gsm8k(p, limit)
    answers = generate(model, tok, [data.gsm8k_messages(p, q["question"]) for q in problems],
                       p["max_new_tokens"], batch_size)
    return score_gsm8k(problems, answers)


def run_humaneval(cfg, model, tok, limit=None, batch_size=16):
    p = cfg["part1"]
    problems = data.load_humaneval(p)[:limit]
    answers = generate(model, tok, [data.humaneval_messages(p, q["prompt"]) for q in problems],
                       p["max_new_tokens"], batch_size)
    return score_humaneval(problems, answers)


def summarize(rows, key):
    n = len(rows)
    return {"n": n, "accuracy": sum(r[key] for r in rows) / n,
            "mean_answer_tokens": sum(r["n_tokens"] for r in rows) / n,
            "tokens_per_pass": sum(r["n_tokens"] / r["passes"] for r in rows if r["passes"]) / n,
            "cut_or_empty": sum(r["cut"] or not r["text"].strip() for r in rows) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["gsm8k", "humaneval"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="first n problems only (smoke test)")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    cfg = load_config()
    torch.manual_seed(cfg["seed"])
    model, tok = load_parent(cfg["part1"])
    tok.padding_side = "left"
    print(f"{cfg['part1']['parent']} | {model.dtype} | {model.device}")
    tok_p, tok_d = load_tokenizers(cfg["part1"])
    print("same prompt as the diffusion model:",
          repr(check_same_prompt(tok_p, tok_d, data.gsm8k_messages(cfg["part1"], "What is 2 + 2?"))))

    t = time.time()
    if args.task == "gsm8k":
        rows, key = run_gsm8k(cfg, model, tok, args.limit, args.batch_size), "correct"
    else:
        rows, key = run_humaneval(cfg, model, tok, args.limit, args.batch_size), "passed"
    summary = {"model": cfg["part1"]["parent"], "task": args.task, "batch_size": args.batch_size,
               "limit": args.limit, "seconds": time.time() - t, **summarize(rows, key)}

    name = args.task if args.limit is None else f"{args.task}_limit{args.limit}"
    d = out_dir(cfg, "part1", "parent")
    with open(d / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / f"{name}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"saved to {d}")


if __name__ == "__main__":
    main()
