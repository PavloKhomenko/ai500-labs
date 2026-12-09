import json

import torch

from .data import reverse_options


class Predictor:
    def __init__(self, cfg):
        self.batch_size = cfg["eval"]["batch_size"]

    @torch.no_grad()
    def predict(self, model, readout, items, reverse=False, batch_size=None):
        model.eval()
        readout.eval()
        size = batch_size or self.batch_size
        items = [reverse_options(x) for x in items] if reverse else items
        encoded = [readout.encode(x) for x in items]
        order, rows = sorted(range(len(items)), key=lambda i: len(encoded[i]["ids"])), [None] * len(items)
        for start in range(0, len(order), size):
            idx = order[start:start + size]
            batch = [encoded[i] for i in idx]
            logits = readout(model, batch).tolist()
            for i, e, z, extra in zip(idx, batch, logits, readout.extras(model, batch)):
                x = items[i]
                rows[i] = {"id": x["id"], "source": x["source"], "type": x["type"], "readout": readout.name,
                           "link": readout.link, "reversed": reverse, "options": [o["name"] for o in x["options"]],
                           "gold": x["gold"], "logits": z[:e["n_logits"]], "prefill_tokens": len(e["ids"]), **extra}
        return rows

    @staticmethod
    def save(rows, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    @staticmethod
    def load(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
