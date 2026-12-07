"""Step 4: accuracy sweep of the batched sampler on the 300 GSM8K problems (and HumanEval for two thresholds).

Configurations come from `part1.sweep` in config.yaml: the threshold rule at every tau, low-confidence and margin at
every k, random at every k (seeded per problem). low_confidence k=1 is not run: step 3 shows it equals tau = 1.0.
Each configuration is saved as soon as it finishes, and finished ones are skipped, so an interrupted run resumes.

    python -m lab3.part1.sweep [--task gsm8k|humaneval|all] [--only threshold_0.9 ...] [--limit N]
"""
import argparse
import json
import time

import torch

from ..common import load_config, out_dir
from . import data
from .baseline import score_gsm8k, score_humaneval, summarize
from .models import check_same_prompt, load_diffusion, load_tokenizers
from .sampler import generate_texts, problem_seed


def configurations(sweep, task):
    if task == "humaneval":
        return [("threshold", t) for t in sweep["humaneval_thresholds"]]
    return ([("threshold", t) for t in sweep["thresholds"]] +
            [("low_confidence", k) for k in sweep["low_confidence_k"]] +
            [("margin", k) for k in sweep["margin_k"]] +
            [("random", k) for k in sweep["random_k"]])


def name(rule, value):
    return f"{rule}_{value}"


def run(cfg, model, tok, task, rule, value, limit, batch_size):
    p = cfg["part1"]
    if task == "gsm8k":
        problems = data.load_gsm8k(p, limit)
        conversations = [data.gsm8k_messages(p, q["question"]) for q in problems]
        ids = [q["id"] for q in problems]
    else:
        problems = data.load_humaneval(p)[:limit]
        conversations = [data.humaneval_messages(p, q["prompt"]) for q in problems]
        ids = [int(q["task_id"].split("/")[1]) for q in problems]
    seeds = [problem_seed(cfg["seed"], i) for i in ids]
    answers, stats = generate_texts(model, tok, conversations, rule, value, p, batch_size, seeds)
    rows = score_gsm8k(problems, answers) if task == "gsm8k" else score_humaneval(problems, answers)
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["gsm8k", "humaneval", "all"], default="all")
    ap.add_argument("--only", nargs="*", default=None, help="configuration names, e.g. threshold_0.9 random_2")
    ap.add_argument("--limit", type=int, default=None, help="first n problems only (smoke test)")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config()
    p = cfg["part1"]
    batch_size = args.batch_size or p["sweep"]["batch_size"]
    torch.manual_seed(cfg["seed"])
    model, tok = load_diffusion(p)
    print(f"{p['diffusion']} | {model.dtype} | {model.device} | batch {batch_size}")
    tok_p, _ = load_tokenizers(p)
    check_same_prompt(tok_p, tok, data.gsm8k_messages(p, "What is 2 + 2?"))

    tasks = ["gsm8k", "humaneval"] if args.task == "all" else [args.task]
    suffix = "" if args.limit is None else f"_limit{args.limit}"
    for task in tasks:
        d = out_dir(cfg, "part1", "sweep", task)
        key = "correct" if task == "gsm8k" else "passed"
        for rule, value in configurations(p["sweep"], task):
            n = name(rule, value)
            if args.only and n not in args.only:
                continue
            summary_file = d / f"{n}{suffix}_summary.json"
            if summary_file.exists():
                print(f"{task} {n}: done, skipped")
                continue
            print(f"{task} {n}:", flush=True)
            t = time.time()
            rows, stats = run(cfg, model, tok, task, rule, value, args.limit, batch_size)
            summary = {"model": p["diffusion"], "task": task, "rule": rule, "value": value, "batch_size": batch_size,
                       "limit": args.limit, "seconds": time.time() - t, "batched_calls": stats["calls"],
                       **summarize(rows, key)}
            with open(d / f"{n}{suffix}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary_file.write_text(json.dumps(summary, indent=1))
            print(f"  accuracy {summary['accuracy']:.3f} | tokens/pass {summary['tokens_per_pass']:.2f} | "
                  f"mean tokens {summary['mean_answer_tokens']:.0f} | cut/empty {summary['cut_or_empty']:.3f} | "
                  f"{summary['seconds']:.0f}s", flush=True)
    print(f"saved to {out_dir(cfg, 'part1', 'sweep')}")


if __name__ == "__main__":
    main()
