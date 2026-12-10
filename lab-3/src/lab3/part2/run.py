import argparse
import json
import os

import pandas as pd
import torch
import wandb
from transformers import set_seed

from lab3.common import load_config, out_dir
from lab3.part2.calibrate import Calibration
from lab3.part2.checks import run_all
from lab3.part2.data import SPLITS as SPLITS_ALL, DecisionData
from lab3.part2.predict import Predictor
from lab3.part2.readouts import Backbone, make_readout
from lab3.part2.train import DecisionTrainer

SPLITS = ["test_seen", "test_held_out", "test_typed", "test_uareviews"]
JOBS = [("val", False)] + [(s, False) for s in SPLITS] + [("test_seen", True), ("test_held_out", True)]


class Runner:
    def __init__(self):
        cfg = load_config()
        self.p2, self.seed = cfg["part2"], cfg["seed"]
        self.out = out_dir(cfg, "part2")
        if not torch.cuda.is_available() and os.environ.get("LAB3_ALLOW_CPU") != "1":
            raise RuntimeError("no GPU visible: turn on the GPU accelerator (or set LAB3_ALLOW_CPU=1)")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("device:", torch.cuda.get_device_name() if self.device == "cuda" else "cpu")
        self.backbone = Backbone(self.p2, self.device)
        dataset = DecisionData(self.p2, self.seed)
        if not all(dataset.file(split).exists() for split in SPLITS_ALL):
            print("data/part2 is missing: rebuilding it from the pinned dataset revisions")
            dataset.save(dataset.build())
        self.data = dataset.load()
        print({split: len(items) for split, items in self.data.items()})

    def readout(self, name):
        return make_readout(name, self.backbone.tok, self.backbone.hidden_size, self.p2).to(self.device)

    def run_dir(self, name, seed):
        return self.out / "runs" / f"{name}-s{seed}"

    def tag(self, name, seed):
        return name if name == "R0" else f"{name}-s{seed}"

    def wandb_run(self, name, job, **config):
        return wandb.init(project=self.p2["wandb_project"], name=name, job_type=job,
                          config={"part2": self.p2, "gpu": torch.cuda.get_device_name() if self.device == "cuda" else None,
                                  **config})

    def check(self, name, n):
        items = self.data["val"][:n // 2] + self.data["val"][-(n - n // 2):]
        readout = self.readout(name)
        fp32 = self.backbone.load(torch.float32) if name == "R3" else None
        result = run_all(self.backbone.load(), readout, items, fp32)
        DecisionData(self.p2, self.seed).check(self.data)
        result["held_out_names_in_training_options"] = 0
        path = self.out / "checks" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        with self.wandb_run(f"check-{name}", "check", readout=name):
            wandb.summary.update(result)
        print(json.dumps(result, indent=1))

    def train(self, name, seed, max_steps=None, micro_batch=None):
        run_dir = self.run_dir(name, seed) if max_steps is None else self.out / "trials" / f"{name}-s{seed}-{max_steps}"
        if (run_dir / "summary.json").exists():
            print(f"{run_dir} is done")
            return
        set_seed(seed)
        model = self.backbone.with_lora()
        readout = self.readout(name)
        with self.wandb_run(f"{name}-s{seed}" + (f"-{max_steps}steps" if max_steps else ""), "train",
                            readout=name, seed=seed, micro_batch=micro_batch or self.p2["train"]["micro_batch"]) as run:
            _, summary = DecisionTrainer(self.p2).train(model, readout, self.data["train"], seed, run_dir,
                                                        max_steps=max_steps, micro_batch=micro_batch)
            run.summary.update({k: v for k, v in summary.items() if k != "gradient_checks"})
            run.summary["gradient_checks"] = json.dumps(summary["gradient_checks"])
            if max_steps is None:
                artifact = wandb.Artifact(f"{name}-s{seed}", type="model")
                artifact.add_dir(str(run_dir))
                run.log_artifact(artifact)
        print(json.dumps(summary, indent=1))

    def predictions(self, name, seed):
        path = lambda split, reverse: self.out / "predictions" / self.tag(name, seed) / f"{split}{'_reversed' if reverse else ''}.jsonl"
        todo = [j for j in JOBS if not path(*j).exists()]
        if todo:
            readout = self.readout(name)
            model = self.backbone.load() if name == "R0" else self.backbone.load_trained(readout, self.run_dir(name, seed))
            predictor = Predictor(self.p2)
            for split, reverse in todo:
                predictor.save(predictor.predict(model, readout, self.data[split], reverse), path(split, reverse))
                print("saved", path(split, reverse))
            del model
            torch.cuda.empty_cache()
        return {j: Predictor.load(path(*j)) for j in JOBS}

    @staticmethod
    def flip_rate(rows, reversed_rows):
        answer = lambda r: r["options"][max(range(len(r["logits"])), key=r["logits"].__getitem__)]
        back = {r["id"]: answer(r) for r in reversed_rows}
        return sum(answer(r) != back[r["id"]] for r in rows) / len(rows)

    def evaluate(self, names, seed):
        rows, figures = [], {}
        for name in names:
            results = self.predictions(name, seed)
            calibration = Calibration(self.p2["eval"]["ece_bins"]).fit(results[("val", False)])
            summary = self.run_dir(name, seed) / "summary.json"
            params = json.loads(summary.read_text())["params_trainable"] if summary.exists() else 0
            for split in SPLITS:
                for kind in ("choice", "noul"):
                    part = [r for r in results[(split, False)] if r["type"] == kind]
                    if not part:
                        continue
                    row = {"readout": name, "seed": seed, "split": split, "type": kind, **calibration.metrics(part),
                           "T": calibration.T[kind], "params_trainable": params}
                    if (split, True) in results:
                        row["flip_rate"] = self.flip_rate(part, results[(split, True)])
                    rows.append(row)
            for split in ("test_seen", "test_held_out", "test_uareviews"):
                figures[f"reliability/{name}/{split}"] = calibration.reliability_diagram(
                    results[(split, False)], f"{self.tag(name, seed)}, {split}")
        table = pd.DataFrame(rows)
        stem = f"metrics_{'_'.join(names)}_s{seed}"
        table.to_csv(self.out / f"{stem}.csv", index=False)
        for key, fig in figures.items():
            fig.savefig(self.out / f"{key.replace('/', '_')}_s{seed}.png", dpi=150)
        with self.wandb_run(f"eval-{'-'.join(names)}-s{seed}", "eval", readouts=names, seed=seed):
            wandb.log({"metrics": wandb.Table(dataframe=table), **{k: wandb.Image(f) for k, f in figures.items()}})
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(table)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("readout", choices=["R0", "R1", "R2", "R3"])
    c.add_argument("--n", type=int, default=16)
    t = sub.add_parser("train")
    t.add_argument("readout", choices=["R1", "R2", "R3"])
    t.add_argument("--seed", type=int, default=None)
    t.add_argument("--max_steps", type=int, default=None)
    t.add_argument("--micro_batch", type=int, default=None)
    p = sub.add_parser("predict")
    p.add_argument("readout", choices=["R0", "R1", "R2", "R3"])
    p.add_argument("--seed", type=int, default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("readouts", nargs="+", choices=["R0", "R1", "R2", "R3"])
    e.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    runner = Runner()
    seed = getattr(args, "seed", None) or runner.seed
    if args.cmd == "check":
        runner.check(args.readout, args.n)
    elif args.cmd == "train":
        runner.train(args.readout, seed, args.max_steps, args.micro_batch)
    elif args.cmd == "predict":
        runner.predictions(args.readout, seed)
    else:
        runner.evaluate(args.readouts, seed)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
