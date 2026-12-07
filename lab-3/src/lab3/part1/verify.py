"""Step 3: checks of the batched sampler on the real Fast-dLLM v2 (fp16, GPU), on the first problems of the GSM8K sample.

1. batch size 1, threshold 0.9 == model.generate(threshold=0.9, small_block_size=8, use_block_cache=False,
   temperature=0), token for token, on 20 problems (reference length rule: max_new_tokens // block_size blocks)
2. batch size 1, low_confidence k=1 == threshold tau=1.0, on the same problems
3. a batch of 8 (threshold 0.9) against the same 8 one by one. Where a row differs, at the first pass where the two
   runs decide differently: the top-1 margin (top-1 minus top-2 probability) of the differing positions, their
   distance to tau and the gap between the two most confident masked positions, against the medians over all commits
4. the random rule (k=2): a batch of 8 against one by one, one seeded generator per problem

    python -m lab3.part1.verify [--n 20] [--batch 8]
"""
import argparse
import json
import statistics
import time

import torch

from ..common import load_config, out_dir
from . import data, scoring
from .models import answer_tokens, load_diffusion, prompt_ids
from .sampler import generate, problem_seed

NEAR_TIE = 0.02


def reference(model, tok, ids, tau, p):
    out = model.generate(torch.tensor([ids], device=model.device), tokenizer=tok, max_new_tokens=p["max_new_tokens"],
                         threshold=tau, small_block_size=p["small_block_size"], block_size=p["block_size"],
                         use_block_cache=False, temperature=0)
    return answer_tokens(out[0, len(ids):].tolist())[0]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def divergence(single, batch, tau):
    """Diagnostics at the first pass where the two traces decide differently (None if they never do)."""
    for t, u in zip(single, batch):
        if t["kind"] != u["kind"]:
            return {"pass": t["pass"], "kind": "different pass kinds"}
        if t["kind"] != "denoise":
            if t["token"] != u["token"]:
                return {"pass": t["pass"], "kind": t["kind"], "position": t["block_start"],
                        "top1_margin": t["top1"] - t["top2"], "near_tie": t["top1"] - t["top2"] < NEAR_TIE}
            continue
        if t["commit"] == u["commit"] and t["token"] == u["token"]:
            continue
        conf = sorted((c for c, m in zip(t["conf"], t["masked"]) if m), reverse=True)
        gap = conf[0] - conf[1] if len(conf) > 1 else None
        positions = []
        for i, col in enumerate(t["cols"]):
            if not t["masked"][i]:
                continue
            commit_differs = t["commit"][i] != u["commit"][i]
            token_differs = t["commit"][i] and u["commit"][i] and t["token"][i] != u["token"][i]
            if commit_differs or token_differs:
                positions.append({"position": t["block_start"] + col, "commit_differs": commit_differs,
                                  "token_differs": token_differs, "conf_single": t["conf"][i],
                                  "conf_batch": u["conf"][i], "top1_margin": t["top1"][i] - t["top2"][i],
                                  "distance_to_tau": abs(t["conf"][i] - tau)})
        smallest = min([gap if gap is not None else 1.0] +
                       [min(q["top1_margin"], q["distance_to_tau"]) for q in positions])
        return {"pass": t["pass"], "kind": "denoise", "positions": positions, "confidence_gap_top2_positions": gap,
                "smallest": smallest, "near_tie": smallest < NEAR_TIE}
    return None


def commit_medians(traces, tau):
    margins, dists, gaps = [], [], []
    for trace in traces:
        for t in trace:
            if t["kind"] != "denoise":
                continue
            conf = sorted((c for c, m in zip(t["conf"], t["masked"]) if m), reverse=True)
            if len(conf) > 1:
                gaps.append(conf[0] - conf[1])
            for i, c in enumerate(t["commit"]):
                if c:
                    margins.append(t["top1"][i] - t["top2"][i])
                    dists.append(abs(t["conf"][i] - tau))
    return {"top1_margin": statistics.median(margins), "distance_to_tau": statistics.median(dists),
            "confidence_gap_top2_positions": statistics.median(gaps), "n_commits": len(margins)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config()
    p = cfg["part1"]
    torch.manual_seed(cfg["seed"])
    model, tok = load_diffusion(p)
    print(f"{p['diffusion']} | {model.dtype} | {model.device}")
    problems = data.load_gsm8k(p, args.n)
    prompts = [prompt_ids(tok, data.gsm8k_messages(p, q["question"])) for q in problems]
    new, bs, sbs = p["max_new_tokens"], p["block_size"], p["small_block_size"]
    run = lambda ps, rule, value, **kw: generate(model, ps, rule, value, new, bs, sbs, **kw)[0]
    report = {}

    t0 = time.time()
    rows = []
    for q, ids in zip(problems, prompts):
        ref = reference(model, tok, ids, 0.9, p)
        ours = run([ids], "threshold", 0.9, max_blocks=new // bs)[0]
        rows.append({"id": q["id"], "same": ref == ours["ids"], "n_tokens": len(ref),
                     "first_diff": first_diff(ref, ours["ids"]),
                     "correct": scoring.is_correct(scoring.extract_answer(tok.decode(ref, skip_special_tokens=True)),
                                                   q["gold"])})
    report["1_reference_tau_0.9"] = {"identical": sum(r["same"] for r in rows), "n": len(rows), "rows": rows}
    print(f"\n1. threshold 0.9 vs model.generate, batch 1: {sum(r['same'] for r in rows)}/{len(rows)} identical "
          f"({time.time() - t0:.0f}s)")
    for r in rows:
        if not r["same"]:
            print(f"   problem {r['id']}: first different token at {r['first_diff']} of {r['n_tokens']}")

    t0 = time.time()
    rows = []
    for q, ids in zip(problems, prompts):
        a = run([ids], "threshold", 1.0)[0]
        b = run([ids], "low_confidence", 1)[0]
        rows.append({"id": q["id"], "same": a["ids"] == b["ids"], "passes_same": a["passes"] == b["passes"],
                     "n_tokens": a["n_tokens"], "first_diff": first_diff(a["ids"], b["ids"])})
    report["2_low_confidence_1_vs_tau_1"] = {"identical": sum(r["same"] for r in rows), "n": len(rows), "rows": rows}
    print(f"\n2. low_confidence k=1 vs threshold 1.0, batch 1: {sum(r['same'] for r in rows)}/{len(rows)} identical "
          f"({time.time() - t0:.0f}s)")

    for name, rule, value in [("3_batch_vs_single_tau_0.9", "threshold", 0.9), ("4_random_k2_batch_vs_single", "random", 2)]:
        t0 = time.time()
        sub, ids8 = problems[:args.batch], prompts[:args.batch]
        seeds = [problem_seed(cfg["seed"], q["id"]) for q in sub]
        single = [run([ids], rule, value, seeds=[s], trace=True)[0] for ids, s in zip(ids8, seeds)]
        batch = run(ids8, rule, value, seeds=seeds, trace=True)
        rows = []
        for q, s, b in zip(sub, single, batch):
            pa = scoring.extract_answer(tok.decode(s["ids"], skip_special_tokens=True))
            pb = scoring.extract_answer(tok.decode(b["ids"], skip_special_tokens=True))
            row = {"id": q["id"], "same_tokens": s["ids"] == b["ids"], "same_answer": pa == pb,
                   "answer_single": pa, "answer_batch": pb, "first_diff": first_diff(s["ids"], b["ids"]),
                   "n_tokens": [s["n_tokens"], b["n_tokens"]]}
            if not row["same_tokens"] and rule == "threshold":
                row["divergence"] = divergence(s["trace"], b["trace"], value)
            rows.append(row)
        entry = {"same_tokens": sum(r["same_tokens"] for r in rows), "same_answer": sum(r["same_answer"] for r in rows),
                 "n": len(rows), "rows": rows}
        if rule == "threshold":
            entry["medians_over_commits"] = commit_medians([s["trace"] for s in single], value)
        report[name] = entry
        print(f"\n{name[0]}. {rule} {value}, batch of {len(rows)} vs one by one: {entry['same_tokens']}/{len(rows)} "
              f"identical tokens, {entry['same_answer']}/{len(rows)} same final answer ({time.time() - t0:.0f}s)")
        if "medians_over_commits" in entry:
            print("   medians over all commits:", {k: round(v, 4) if isinstance(v, float) else v
                                                   for k, v in entry["medians_over_commits"].items()})
        for r in rows:
            if not r["same_tokens"]:
                print(f"   problem {r['id']}: first different token at {r['first_diff']}, answers "
                      f"{r['answer_single']} / {r['answer_batch']}")
                d = r.get("divergence")
                if d:
                    print("     " + json.dumps(d))

    path = out_dir(cfg, "part1", "verify") / "verify.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
