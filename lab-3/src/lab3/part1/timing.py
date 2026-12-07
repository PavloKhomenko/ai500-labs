"""Step 5: speed of the parent and of diffusion decoding on the first 48 problems of the GSM8K sample.

Batch 1: the parent (key-value cache), threshold tau in `timing.thresholds` and the most accurate fixed-k
configuration of the sweep. Batches 4 and 16: the parent and tau = `timing.batched_threshold`. Every diffusion row
uses the same batched sampler (no block cache). Prompts are batched in the same order for every configuration.

Per configuration and batch size: answer tokens per second (answer tokens up to <|im_end|>, cut at max_new_tokens,
over the GPU time of generation only), batched forward calls per answer token and mean time per call, so that
    tokens/s = 1 / (calls per token * time per call)
    speedup over the parent = (parent calls per token / calls per token) * (parent time per call / time per call).

    python -m lab3.part1.timing [--fixed_k margin_2] [--limit N]
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ..common import load_config, out_dir
from . import data, scoring
from .baseline import generate_batch
from .models import ForwardCounter, check_same_prompt, load_diffusion, load_parent, prompt_ids
from .sampler import generate as diffusion_generate, problem_seed

FIXED_K = ("low_confidence", "margin", "random")


def best_fixed_k(cfg):
    """Most accurate fixed-k configuration of the GSM8K sweep (ties: more tokens per pass)."""
    best = None
    for path in Path(out_dir(cfg, "part1", "sweep", "gsm8k")).glob("*_summary.json"):
        s = json.loads(path.read_text())
        if s["rule"] in FIXED_K and s["limit"] is None:
            if best is None or (s["accuracy"], s["tokens_per_pass"]) > (best["accuracy"], best["tokens_per_pass"]):
                best = s
    if best is None:
        raise FileNotFoundError("no fixed-k sweep results found: run the sweep first or pass --fixed_k")
    return best["rule"], best["value"]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def device_name():
    return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"


def timed(fn):
    sync()
    t = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t


def run(name, counter, prompts, order, batch_size, gen_batch, problems, tok):
    """Generate all prompts in batches; time only the generation calls."""
    counter.n = 0
    seconds, answers = 0.0, [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        out, dt = timed(lambda: gen_batch([prompts[i] for i in idx], idx))
        seconds += dt
        for i, a in zip(idx, out):
            answers[i] = a
    tokens = sum(len(a) for a in answers)
    correct = sum(scoring.is_correct(scoring.extract_answer(tok.decode(a, skip_special_tokens=True)), q["gold"])
                  for a, q in zip(answers, problems))
    row = {"configuration": name, "batch_size": batch_size, "n": len(prompts), "answer_tokens": tokens,
           "seconds": seconds, "calls": counter.n, "tokens_per_second": tokens / seconds,
           "calls_per_token": counter.n / tokens, "seconds_per_call": seconds / counter.n,
           "accuracy": correct / len(prompts)}
    print(f"  {name:22s} batch {batch_size:2d} | {row['tokens_per_second']:7.1f} tok/s | "
          f"{row['calls_per_token']:.3f} calls/tok | {1000 * row['seconds_per_call']:6.1f} ms/call | "
          f"{seconds:6.1f}s | acc {row['accuracy']:.2f}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed_k", default=None, help="fixed-k configuration to time, e.g. margin_2 (default: best of sweep)")
    ap.add_argument("--limit", type=int, default=None, help="fewer problems (smoke test)")
    args = ap.parse_args()

    cfg = load_config()
    p, t = cfg["part1"], cfg["part1"]["timing"]
    torch.manual_seed(cfg["seed"])
    if args.fixed_k:
        rule, value = args.fixed_k.rsplit("_", 1)
        fixed = (rule, int(value))
    else:
        fixed = best_fixed_k(cfg)
    print(f"fixed-k configuration: {fixed[0]} {fixed[1]}")

    parent, tok_p = load_parent(p)
    diff, tok_d = load_diffusion(p)
    print(f"{p['parent']} and {p['diffusion']} | {diff.dtype} | {device_name()}")
    problems = data.load_gsm8k(p, args.limit or t["n_problems"])
    check_same_prompt(tok_p, tok_d, data.gsm8k_messages(p, problems[0]["question"]))
    prompts = [prompt_ids(tok_d, data.gsm8k_messages(p, q["question"])) for q in problems]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    seeds = [problem_seed(cfg["seed"], q["id"]) for q in problems]
    new = p["max_new_tokens"]
    c_parent, c_diff = ForwardCounter(parent.model), ForwardCounter(diff.model)

    def parent_batch(batch, idx):
        return [a for a, _ in generate_batch(parent, batch, new, tok_p.pad_token_id)]

    def diffusion_batch(rule, value):
        def gen(batch, idx):
            rows, _ = diffusion_generate(diff, batch, rule, value, new, p["block_size"], p["small_block_size"],
                                         seeds=[seeds[i] for i in idx])
            return [r["ids"] for r in rows]
        return gen

    print("warm-up")
    parent_batch(prompts[:2], [0, 1])
    diffusion_batch("threshold", 0.9)(prompts[:2], [0, 1])

    configs = [("parent", c_parent, parent_batch, tok_p, t["batch_sizes"])]
    for tau in t["thresholds"]:
        sizes = t["batch_sizes"] if tau == t["batched_threshold"] else [1]
        configs.append((f"threshold_{tau}", c_diff, diffusion_batch("threshold", tau), tok_d, sizes))
    configs.append((f"{fixed[0]}_{fixed[1]}", c_diff, diffusion_batch(*fixed), tok_d, [1]))

    rows = []
    for batch_size in t["batch_sizes"]:
        print(f"batch size {batch_size}:")
        for name, counter, gen, tok, sizes in configs:
            if batch_size in sizes:
                rows.append(run(name, counter, prompts, order, batch_size, gen, problems, tok))
    c_parent.remove()
    c_diff.remove()

    for r in rows:
        base = next(x for x in rows if x["configuration"] == "parent" and x["batch_size"] == r["batch_size"])
        r["speedup"] = r["tokens_per_second"] / base["tokens_per_second"]
        r["calls_ratio"] = base["calls_per_token"] / r["calls_per_token"]
        r["time_per_call_ratio"] = base["seconds_per_call"] / r["seconds_per_call"]
    print("\nspeedup over the parent = calls ratio x time-per-call ratio")
    for r in rows:
        print(f"  {r['configuration']:22s} batch {r['batch_size']:2d} | speedup {r['speedup']:.2f} = "
              f"{r['calls_ratio']:.2f} x {r['time_per_call_ratio']:.3f}")

    result = {"gpu": device_name(), "torch": torch.__version__, "n_problems": len(problems),
              "max_new_tokens": new, "fixed_k": list(fixed), "rows": rows}
    path = out_dir(cfg, "part1", "timing") / ("timing.json" if args.limit is None else f"timing_limit{args.limit}.json")
    path.write_text(json.dumps(result, indent=1))
    print(f"saved to {path}")


if __name__ == "__main__":
    main()
