"""Step 6: tables, paired tests and plots from the saved results. No GPU needed.

Reads results/part1/{parent,sweep,timing} and writes results/part1/evaluation/:
tables.md, evaluation.json and three figures.

    python -m lab3.part1.evaluate [--results DIR] [--n_boot 10000]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import binomtest

from ..common import load_config

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).parents[3] / "results" / "part1"
KEY = {"gsm8k": "correct", "humaneval": "passed"}
ID = {"gsm8k": "id", "humaneval": "task_id"}
RULE_ORDER = ["parent", "threshold", "low_confidence", "margin", "random"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
STYLE = {
    "parent": ("#666666", "*", "parent"),
    "threshold": ("#257de0", "o", "threshold τ"),
    "low_confidence": ("#f47230", "s", "low-confidence k"),
    "margin": ("#f47230", "D", "margin k"),
    "random": ("#00b894", "^", "random k"),
}
SHORT = {"parent": "parent", "threshold": "τ={}", "low_confidence": "lc{}", "margin": "m{}", "random": "r{}"}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [centre - half, centre + half]


def load_rows(path, task):
    rows = [json.loads(line) for line in open(path)]
    return {r[ID[task]]: bool(r[KEY[task]]) for r in rows}


def paired(a, b, rng, n_boot):
    ids = sorted(a)
    x = np.array([a[i] for i in ids], float)
    y = np.array([b[i] for i in ids], float)
    a_only, b_only = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    p = binomtest(a_only, a_only + b_only).pvalue if a_only + b_only else 1.0
    idx = rng.integers(0, len(ids), (n_boot, len(ids)))
    diffs = (y[idx] - x[idx]).mean(1)
    return {"difference": float(y.mean() - x.mean()), "difference_ci": np.percentile(diffs, [2.5, 97.5]).tolist(),
            "a_only": a_only, "b_only": b_only, "mcnemar_p": float(p)}


def sort_key(c):
    v = c["value"] or 0
    return RULE_ORDER.index(c["rule"]), -v if c["rule"] == "threshold" else v


def configurations(results, task):
    out = [{"name": "parent", "rule": "parent", "value": None,
            "summary": json.loads((results / "parent" / f"{task}_summary.json").read_text()),
            "rows": load_rows(results / "parent" / f"{task}.jsonl", task)}]
    for path in (results / "sweep" / task).glob("*_summary.json"):
        s = json.loads(path.read_text())
        if s["limit"] is not None:
            continue
        name = path.name[:-len("_summary.json")]
        out.append({"name": name, "rule": s["rule"], "value": s["value"], "summary": s,
                    "rows": load_rows(path.with_name(name + ".jsonl"), task)})
    return sorted(out, key=sort_key)


def evaluate_task(results, task, rng, n_boot):
    configs = configurations(results, task)
    parent = configs[0]["rows"]
    table = []
    for c in configs:
        n, k = len(c["rows"]), sum(c["rows"].values())
        row = {"name": c["name"], "rule": c["rule"], "value": c["value"], "n": n, "correct": k,
               "accuracy": k / n, "accuracy_ci": wilson(k, n),
               "tokens_per_pass": c["summary"]["tokens_per_pass"],
               "mean_answer_tokens": c["summary"]["mean_answer_tokens"],
               "cut_or_empty": c["summary"]["cut_or_empty"]}
        if c["rule"] != "parent":
            row["vs_parent"] = paired(parent, c["rows"], rng, n_boot)
        table.append(row)
    return configs, table


def confidence_vs_random(configs, rng, n_boot):
    by_name = {c["name"]: c for c in configs}
    out = []
    for k in sorted(c["value"] for c in configs if c["rule"] == "random"):
        confidence = (["threshold_1.0"] if k == 1 else [f"low_confidence_{k}", f"margin_{k}"])
        confidence = [by_name[n] for n in confidence if n in by_name]
        if not confidence:
            continue
        best = max(confidence, key=lambda c: sum(c["rows"].values()))
        random = by_name[f"random_{k}"]
        acc = {c["name"]: sum(c["rows"].values()) / len(c["rows"]) for c in confidence + [random]}
        out.append({"k": k, "confidence": {n: acc[n] for n in acc if n != random["name"]},
                    "random": acc[random["name"]], "best_confidence": best["name"],
                    "best_vs_random": paired(random["rows"], best["rows"], rng, n_boot)})
    return out


def timing_table(results, gsm8k_table):
    path = results / "timing" / "timing.json"
    if not path.exists():
        return None
    timing = json.loads(path.read_text())
    accuracy = {r["name"]: (r["accuracy"], r["accuracy_ci"]) for r in gsm8k_table}
    for r in timing["rows"]:
        r["accuracy_300"], r["accuracy_300_ci"] = accuracy.get(r["configuration"], (None, None))
    return timing


def pct(x):
    return f"{100 * x:.1f}"


def p_value(p):
    return f"{p:.2g}" if p >= 0.001 else "<0.001"


def markdown(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def accuracy_markdown(table):
    rows = []
    for r in table:
        vs = r.get("vs_parent")
        rows.append([r["name"], f"{pct(r['accuracy'])} [{pct(r['accuracy_ci'][0])}, {pct(r['accuracy_ci'][1])}]",
                     f"{r['tokens_per_pass']:.2f}", f"{r['mean_answer_tokens']:.0f}", pct(r["cut_or_empty"]),
                     "—" if vs is None else f"{100 * vs['difference']:+.1f} [{100 * vs['difference_ci'][0]:+.1f}, "
                                            f"{100 * vs['difference_ci'][1]:+.1f}]",
                     "—" if vs is None else f"{vs['a_only']} / {vs['b_only']}",
                     "—" if vs is None else p_value(vs["mcnemar_p"])])
    return markdown(["configuration", "accuracy % [95% CI]", "tokens/pass", "mean tokens", "cut/empty %",
                     "Δ vs parent, pts [95% CI]", "parent-only / diffusion-only", "McNemar p"], rows)


def gap_markdown(gaps):
    rows = [[g["k"], ", ".join(f"{n} {pct(a)}" for n, a in g["confidence"].items()), pct(g["random"]),
             f"{100 * g['best_vs_random']['difference']:+.1f} [{100 * g['best_vs_random']['difference_ci'][0]:+.1f}, "
             f"{100 * g['best_vs_random']['difference_ci'][1]:+.1f}]", p_value(g["best_vs_random"]["mcnemar_p"])]
            for g in gaps]
    return markdown(["k", "confidence-ordered %", "random %", "best confidence − random, pts [95% CI]", "McNemar p"],
                    rows)


def timing_markdown(timing):
    rows = [[r["configuration"], r["batch_size"], f"{r['tokens_per_second']:.1f}", f"{r['calls_per_token']:.3f}",
             f"{1000 * r['seconds_per_call']:.1f}", f"{r['speedup']:.2f}", f"{r['calls_ratio']:.2f}",
             f"{r['time_per_call_ratio']:.3f}", "—" if r["accuracy_300"] is None else pct(r["accuracy_300"])]
            for r in timing["rows"]]
    return markdown(["configuration", "batch", "tokens/s", "calls/token", "ms/call", "speedup", "calls ratio",
                     "time-per-call ratio", "GSM8K accuracy % (300)"], rows)


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def point(ax, x, y, ci, rule, label, seen):
    colour, marker, legend = STYLE[rule]
    ax.errorbar(x, y, yerr=[[y - ci[0]], [ci[1] - y]], fmt=marker, color=colour,
                markersize=14 if rule == "parent" else 8, elinewidth=1.2,
                capsize=3, markeredgecolor="white", markeredgewidth=1,
                label=None if rule in seen else legend)
    seen.add(rule)
    offset = (8, -12) if rule == "low_confidence" else (8, 4)
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=8, color=TEXT)


def short(rule, value):
    return SHORT[rule].format(value)


def plot_accuracy_vs_tokens_per_pass(table, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    seen = set()
    for r in table:
        point(ax, r["tokens_per_pass"], 100 * r["accuracy"], [100 * c for c in r["accuracy_ci"]], r["rule"],
              short(r["rule"], r["value"]), seen)
    style_axes(ax)
    ax.set_xlabel("answer tokens per model call", color=TEXT)
    ax.set_ylabel("GSM8K accuracy, % (95% CI)", color=TEXT)
    ax.set_title("GSM8K accuracy vs tokens committed per call (300 problems)", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_accuracy_vs_speed(timing, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    seen = set()
    for r in timing["rows"]:
        if r["batch_size"] != 1 or r["accuracy_300"] is None:
            continue
        rule, _, value = r["configuration"].rpartition("_")
        rule = rule or "parent"
        point(ax, r["tokens_per_second"], 100 * r["accuracy_300"], [100 * c for c in r["accuracy_300_ci"]], rule,
              "parent" if rule == "parent" else short(rule, value), seen)
    style_axes(ax)
    ax.set_xlabel(f"tokens per second, batch size 1 ({timing['gpu']}, {timing['n_problems']} problems)", color=TEXT)
    ax.set_ylabel("GSM8K accuracy, % (95% CI, 300 problems)", color=TEXT)
    ax.set_title("Accuracy vs decoding speed at batch size 1", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_speedup_vs_batch(timing, configuration, path):
    rows = sorted((r for r in timing["rows"] if r["configuration"] == configuration), key=lambda r: r["batch_size"])
    if len(rows) < 2:
        return False
    b = [r["batch_size"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    left.plot(b, [r["speedup"] for r in rows], "-o", color=STYLE["threshold"][0], linewidth=2, markersize=8)
    for x, r in zip(b, rows):
        left.annotate(f"{r['speedup']:.2f}×", (x, r["speedup"]), xytext=(0, 8), textcoords="offset points",
                      ha="center", fontsize=9, color=TEXT)
    left.set_title(f"Speedup of {configuration} over the parent", color=TEXT, loc="left")
    left.set_ylabel("speedup (tokens/s ratio)", color=TEXT)
    for key, colour, marker, label in [("calls_ratio", "#257de0", "o", "calls ratio (fewer calls)"),
                                       ("time_per_call_ratio", "#f47230", "s", "time-per-call ratio (cost per call)")]:
        right.plot(b, [r[key] for r in rows], "-" + marker, color=colour, linewidth=2, markersize=8, label=label)
    right.set_title("speedup = calls ratio × time-per-call ratio", color=TEXT, loc="left")
    right.set_ylabel("ratio, parent ÷ diffusion", color=TEXT)
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks(b, [str(x) for x in b])
        ax.set_xlabel("batch size", color=TEXT)
        ax.set_ylim(0, 1.15 * ax.get_ylim()[1])
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--n_boot", type=int, default=10_000)
    args = ap.parse_args()

    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    out = args.results / "evaluation"
    out.mkdir(parents=True, exist_ok=True)

    gsm8k_configs, gsm8k = evaluate_task(args.results, "gsm8k", rng, args.n_boot)
    _, humaneval = evaluate_task(args.results, "humaneval", rng, args.n_boot)
    gaps = confidence_vs_random(gsm8k_configs, rng, args.n_boot)
    timing = timing_table(args.results, gsm8k)

    sections = ["# Part 1 evaluation", "",
                f"Paired comparisons: exact McNemar test and paired bootstrap ({args.n_boot} resamples) "
                "on the same problems. Accuracy intervals: Wilson 95%.", "",
                "## GSM8K (300 problems)", "", accuracy_markdown(gsm8k), "",
                "## HumanEval pass@1 (164 problems)", "", accuracy_markdown(humaneval), "",
                "## Confidence-ordered vs random unmasking (GSM8K)", "",
                "k = 1 confidence is tau = 1.0 (equal to low-confidence k = 1, step 3).", "", gap_markdown(gaps), ""]
    figures = ["accuracy_vs_tokens_per_pass.png"]
    plot_accuracy_vs_tokens_per_pass(gsm8k, out / figures[0])
    if timing:
        sections += ["## Timing", "", timing_markdown(timing), ""]
        plot_accuracy_vs_speed(timing, out / "accuracy_vs_speed.png")
        figures.append("accuracy_vs_speed.png")
        batched = cfg["part1"]["timing"]["batched_threshold"]
        if plot_speedup_vs_batch(timing, f"threshold_{batched}", out / "speedup_vs_batch.png"):
            figures.append("speedup_vs_batch.png")
    sections += ["## Figures", ""] + [f"![{f}]({f})" for f in figures]

    (out / "tables.md").write_text("\n".join(sections) + "\n")
    (out / "evaluation.json").write_text(json.dumps(
        {"gsm8k": gsm8k, "humaneval": humaneval, "confidence_vs_random": gaps, "timing": timing}, indent=1))
    print("\n".join(sections))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
