import gzip
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).parents[3] / "data" / "part2"
SPLITS = ["train", "val", "test_seen", "test_held_out", "test_typed", "test_uareviews"]


def option(name, description=None):
    return {"name": name, "description": description}


def reverse_options(item):
    return {**item, "options": item["options"][::-1], "gold": len(item["options"]) - 1 - item["gold"]}


class DecisionData:
    def __init__(self, cfg, seed, path=DATA_DIR):
        self.cfg, self.seed, self.path = cfg["data"], seed, Path(path)
        self.held_out = set(self.cfg["held_out"])

    def rng(self, name):
        return random.Random(f"{self.seed}-{name}")   # one stream per split: changing one split keeps the others

    def load_raw(self, name, split, config=None):
        src = self.cfg[name]
        return load_dataset(src["repo"], config, split=split, revision=src["revision"])

    def item(self, rng, options, gold_name, **fields):
        options = rng.sample(options, len(options))
        return {**fields, "options": options, "gold": [o["name"] for o in options].index(gold_name)}

    def banking(self, split):
        ds, rng = self.load_raw("banking77", split), self.rng(f"banking-{split}")
        names = [n.replace("_", " ").removesuffix("?") for n in ds.features["label"].names]
        assert self.held_out <= set(names), self.held_out - set(names)
        pools = {held: [n for n in names if (n in self.held_out) == held] for held in (False, True)}
        seen, held_out = [], []
        for i, row in enumerate(ds):
            gold = names[row["label"]]
            is_held_out = gold in self.held_out
            if split == "train" and is_held_out:
                continue
            others = [n for n in pools[is_held_out] if n != gold]
            chosen = [gold] + rng.sample(others, self.cfg["n_options"] - 1)
            (held_out if is_held_out else seen).append(self.item(
                rng, [option(n) for n in chosen], gold, id=f"banking-{split}-{i}", case_id=f"banking-{split}-{i}",
                source="banking77", type="choice", state=row["text"], question=self.cfg["banking_question"]))
        return seen, held_out

    def typed(self, split):
        rng, items = self.rng(f"typed-{split}"), []
        for row in self.load_raw("typed_decisions", split, "all"):
            questions, gold = json.loads(row["questions"]), json.loads(row["gold"])
            for key, q in questions.items():
                if q["type"] == "score":
                    continue
                criteria, label = q.get("criteria") or {}, gold[key]["label"]
                if q["type"] == "noul":
                    options = [option("yes", criteria.get("true")), option("no", criteria.get("false"))]
                    label = {"true": "yes", "false": "no"}[label]
                else:
                    options = [option(name, text) for name, text in criteria.items()]
                items.append(self.item(rng, options, label, id=f"{row['id']}-{key}", case_id=row["id"],
                                       source="typed_decisions", type=q["type"], state=row["state"],
                                       question=q["instructions"]))
        return items

    def uareviews(self):
        ds = self.load_raw("uareviews", "train")     # one HF split; the real split is a column
        rng, names = self.rng("uareviews"), sorted(set(ds["final_category"]))
        assert len(names) == 5, names
        return [self.item(rng, [option(n) for n in names], row["final_category"], id=f"uareviews-{row['id']}",
                          case_id=f"uareviews-{row['id']}", source="uareviews", type="choice", state=row["content"],
                          question=self.cfg["uareviews_question"])
                for row in ds if row["split"] == "test"]

    def split_val(self, items, name):
        cases = sorted({x["case_id"] for x in items})
        val = set(self.rng(f"val-{name}").sample(cases, round(self.cfg["val_fraction"] * len(cases))))
        return [x for x in items if x["case_id"] not in val], [x for x in items if x["case_id"] in val]

    def build(self):
        bank_train, bank_val = self.split_val(self.banking("train")[0], "banking")
        typed_train, typed_val = self.split_val(self.typed("train"), "typed")
        seen, held_out = self.banking("test")
        return {"train": bank_train + typed_train, "val": bank_val + typed_val, "test_seen": seen,
                "test_held_out": held_out, "test_typed": self.typed("test"), "test_uareviews": self.uareviews()}

    def file(self, split):
        return self.path / f"{split}.jsonl.gz"

    def save(self, data):
        existing = [s for s in SPLITS if self.file(s).exists()]
        if existing:
            raise FileExistsError(f"{self.path} already has {existing}: the option lists are fixed, use load()")
        self.path.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data[split])
            self.file(split).write_bytes(gzip.compress(text.encode(), mtime=0))

    def load(self):
        return {s: [json.loads(line) for line in gzip.decompress(self.file(s).read_bytes()).decode().splitlines()]
                for s in SPLITS}

    def check(self, data):
        for x in data["train"] + data["val"]:
            assert not self.held_out & {o["name"] for o in x["options"]}, x["id"]
        cases = {s: {x["case_id"] for x in data[s]} for s in SPLITS}
        states = {s: {x["state"] for x in data[s]} for s in SPLITS}
        for a, b in [("train", "val")] + [(a, b) for a in ("train", "val") for b in SPLITS[2:]]:
            assert not cases[a] & cases[b], f"shared cases: {a}, {b}"
            assert not states[a] & states[b], f"shared texts: {a}, {b}"
        for split, held in (("test_seen", False), ("test_held_out", True)):
            assert all((o["name"] in self.held_out) == held for x in data[split] for o in x["options"]), split
        for s in SPLITS:
            assert len({x["id"] for x in data[s]}) == len(data[s]), f"repeated ids: {s}"
            for x in data[s]:
                assert len({o["name"] for o in x["options"]}) == len(x["options"]) and 0 <= x["gold"] < len(x["options"])
                assert x["source"] != "banking77" or len(x["options"]) == self.cfg["n_options"]
        return {s: dict(Counter(f"{x['source']}/{x['type']}" for x in data[s])) for s in SPLITS}
