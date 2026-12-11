import argparse
import json
import os
import re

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

    def fetch(self, artifact, dest):
        if os.environ.get("WANDB_MODE") in ("offline", "disabled"):
            return False
        try:
            api = wandb.Api()
            entity = os.environ.get("WANDB_ENTITY") or api.default_entity
            api.artifact(f"{entity}/{self.p2['wandb_project']}/{artifact}:latest").download(str(dest))
            print(f"downloaded {artifact} from W&B to {dest}")
            return True
        except Exception as e:
            print(f"{artifact} is not on W&B: {str(e)[:100]}")
            return False

    def upload(self, artifact, kind, path, run_name):
        with self.wandb_run(run_name, kind) as run:
            a = wandb.Artifact(artifact, type=kind)
            a.add_dir(str(path)) if path.is_dir() else a.add_file(str(path))
            run.log_artifact(a)

    def trained_dir(self, name, seed):
        run_dir = self.run_dir(name, seed)
        if not (run_dir / "summary.json").exists():
            self.fetch(f"{name}-s{seed}", run_dir)
        return run_dir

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
        with self.wandb_run(f"check-{name}", "check", readout=name) as run:
            run.summary.update(result)
            artifact = wandb.Artifact(f"check-{name}", type="check")
            artifact.add_file(str(path))
            run.log_artifact(artifact)
        print(json.dumps(result, indent=1))

    def train(self, name, seed, max_steps=None, micro_batch=None):
        run_dir = self.run_dir(name, seed) if max_steps is None else self.out / "trials" / f"{name}-s{seed}-{max_steps}"
        if (run_dir / "summary.json").exists() or (max_steps is None and (self.trained_dir(name, seed) / "summary.json").exists()):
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
        folder = path("val", False).parent
        if any(not path(*j).exists() for j in JOBS):
            self.fetch(f"pred-{self.tag(name, seed)}", folder)
        todo = [j for j in JOBS if not path(*j).exists()]
        if todo:
            readout = self.readout(name)
            model = self.backbone.load() if name == "R0" else self.backbone.load_trained(readout, self.trained_dir(name, seed))
            predictor = Predictor(self.p2)
            for split, reverse in todo:
                predictor.save(predictor.predict(model, readout, self.data[split], reverse), path(split, reverse))
                print("saved", path(split, reverse))
            del model
            torch.cuda.empty_cache()
            self.upload(f"pred-{self.tag(name, seed)}", "predictions", folder, f"predict-{self.tag(name, seed)}")
        return {j: Predictor.load(path(*j)) for j in JOBS}

    @staticmethod
    def flip_rate(rows, reversed_rows):
        answer = lambda r: r["options"][max(range(len(r["logits"])), key=r["logits"].__getitem__)]
        back = {r["id"]: answer(r) for r in reversed_rows}
        return sum(answer(r) != back[r["id"]] for r in rows) / len(rows)

    @staticmethod
    def group(row):
        if row["source"] == "typed_decisions":
            return re.sub(r"_\d+-.*$", "", row["id"])
        return row["options"][row["gold"]]

    def breakdown(self, name, calibration, results):
        rows = []
        for split in SPLITS:
            for kind in ("choice", "noul"):
                part = [r for r in results[(split, False)] if r["type"] == kind]
                groups = sorted({self.group(r) for r in part})
                for g in groups:
                    sub = [r for r in part if self.group(r) == g]
                    conf, correct = calibration.outcomes(sub, True)
                    predicted = [r["options"][max(range(len(r["logits"])), key=r["logits"].__getitem__)] for r in sub]
                    rows.append({"readout": name, "split": split, "type": kind, "group": g, "n": len(sub),
                                 "accuracy": correct.mean(), "confidence_scaled": conf.mean(),
                                 "predicted_most": max(set(predicted), key=predicted.count)})
        return rows

    def evaluate(self, names, seed):
        rows, groups, figures = [], [], {}
        for name in names:
            results = self.predictions(name, seed)
            calibration = Calibration(self.p2["eval"]["ece_bins"]).fit(results[("val", False)])
            summary = (self.run_dir(name, seed) if name == "R0" else self.trained_dir(name, seed)) / "summary.json"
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
            groups += self.breakdown(name, calibration, results)
            for split in ("test_seen", "test_held_out", "test_uareviews"):
                figures[f"reliability/{name}/{split}"] = calibration.reliability_diagram(
                    results[(split, False)], f"{self.tag(name, seed)}, {split}")
        table = pd.DataFrame(rows)
        stem = f"{'-'.join(names)}-s{seed}"
        folder = self.out / "eval" / stem
        folder.mkdir(parents=True, exist_ok=True)
        table.to_csv(folder / "metrics.csv", index=False)
        by_group = pd.DataFrame(groups)
        by_group.to_csv(folder / "metrics_by_group.csv", index=False)
        for key, fig in figures.items():
            fig.savefig(folder / f"{key.replace('/', '_')}.png", dpi=150)
        with self.wandb_run(f"eval-{stem}", "eval", readouts=names, seed=seed) as run:
            wandb.log({"metrics": wandb.Table(dataframe=table), "metrics_by_group": wandb.Table(dataframe=by_group), **{k: wandb.Image(f) for k, f in figures.items()}})
            artifact = wandb.Artifact(f"eval-{stem}", type="eval")
            artifact.add_dir(str(folder))
            run.log_artifact(artifact)
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(table)
            print(by_group[by_group.split != "test_seen"].pivot_table(index=["split", "type", "group"], columns="readout",
                                                                     values="accuracy").round(3))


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
