import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_expit, logsumexp


def log_probs(row, T=1.0):
    z = np.asarray(row["logits"], dtype=np.float64) / T
    if row["link"] == "softmax":
        return z - logsumexp(z)
    if row["type"] == "noul":
        assert len(z) == 1, row["id"]
        return np.array([log_expit(z[0] if name == "yes" else -z[0]) for name in row["options"]])
    return log_expit(z) - logsumexp(log_expit(z))


class Calibration:
    FIT_ON = {"choice": "banking77", "noul": "typed_decisions"}
    LOG_T = (-4.0, 4.0)

    def __init__(self, n_bins=15):
        self.n_bins, self.T, self.n_fit = n_bins, {}, {}

    @staticmethod
    def nll(rows, T=1.0):
        return -float(np.mean([log_probs(r, T)[r["gold"]] for r in rows]))

    def fit_one(self, rows):
        grid = np.linspace(*self.LOG_T, 81)                   # the sigmoid link is not convex in T: scan, then refine
        best = int(np.argmin([self.nll(rows, np.exp(t)) for t in grid]))
        assert 0 < best < len(grid) - 1, "the temperature is at the edge of the search range"
        return float(np.exp(minimize_scalar(lambda t: self.nll(rows, np.exp(t)), method="bounded",
                                            bounds=(grid[best - 1], grid[best + 1])).x))

    def fit(self, val_rows):
        for kind, source in self.FIT_ON.items():
            rows = [r for r in val_rows if r["type"] == kind and r["source"] == source]
            self.T[kind], self.n_fit[kind] = self.fit_one(rows), len(rows)
        return self

    def outcomes(self, rows, scaled):
        logp = [log_probs(r, self.T[r["type"]] if scaled else 1.0) for r in rows]
        return (np.array([np.exp(p.max()) for p in logp]),
                np.array([p.argmax() == r["gold"] for p, r in zip(logp, rows)], dtype=float))

    def bins(self, rows, scaled):
        conf, correct = self.outcomes(rows, scaled)
        which = np.clip(np.ceil(conf * self.n_bins).astype(int) - 1, 0, self.n_bins - 1)
        return [(np.mean(which == b), conf[which == b].mean(), correct[which == b].mean()) for b in np.unique(which)]

    def ece(self, rows, scaled):
        return float(sum(share * abs(conf - acc) for share, conf, acc in self.bins(rows, scaled)))

    def metrics(self, rows):
        gold = [r["options"][r["gold"]] for r in rows]
        out = {"n": len(rows), "accuracy": float(self.outcomes(rows, False)[1].mean()),
               "majority_share": max(gold.count(g) for g in set(gold)) / len(gold),
               "ece": self.ece(rows, False), "ece_scaled": self.ece(rows, True),
               "prefill_tokens": float(np.mean([r["prefill_tokens"] for r in rows]))}
        if "answer_mass" in rows[0]:
            out["answer_mass"] = float(np.mean([r["answer_mass"] for r in rows]))
        return out

    def reliability_diagram(self, rows, title):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
        for ax, scaled in zip(axes, (False, True)):
            share, conf, acc = map(np.array, zip(*self.bins(rows, scaled)))
            ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
            ax.plot(conf, acc, color="tab:blue", lw=1)
            ax.scatter(conf, acc, s=15 + 300 * share, color="tab:blue")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence",
                   title=f"{'after' if scaled else 'before'} temperature, ECE {self.ece(rows, scaled):.3f}")
        axes[0].set_ylabel("accuracy")
        fig.suptitle(f"{title} (marker area: share of items)")
        fig.tight_layout()
        return fig
