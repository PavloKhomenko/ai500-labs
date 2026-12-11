import torch
import torch.nn.functional as F

from .data import reverse_options


def log_pi(z):
    return F.logsigmoid(z) - F.logsigmoid(z).logsumexp(-1, keepdim=True)


@torch.no_grad()
def r3_packing(model, readout, items):
    worst = 0.0
    for x in items:
        packed = readout(model, [readout.encode(x)])[0]
        single = torch.cat([readout(model, [e])[0] for e in readout.separate(x)])
        a, b = (log_pi(packed), log_pi(single)) if x["type"] == "choice" else (F.logsigmoid(packed), F.logsigmoid(single))
        worst = max(worst, (a - b).abs().max().item())
    return worst


@torch.no_grad()
def r3_reversal(model, readout, items):
    worst = 0.0
    for x in items:
        forward = log_pi(readout(model, [readout.encode(x)])[0])
        backward = log_pi(readout(model, [readout.encode(reverse_options(x))])[0]).flip(0)
        worst = max(worst, (forward - backward).abs().max().item())
    return worst


@torch.no_grad()
def r1_sees_later_options(model, readout, item):
    changed = {**item, "options": item["options"][:-1] + [{"name": "something else entirely", "description": None}]}
    a, b = (readout(model, [readout.encode(x)])[0][0].item() for x in (item, changed))
    return abs(a - b)


def run_all(model, readout, items, fp32_model=None):
    choices = [x for x in items if x["type"] == "choice"]
    out = {"batch_vs_single": readout.check_batching(model, items)}
    if readout.name == "R1":
        out["first_logit_change_from_last_option"] = r1_sees_later_options(model, readout, choices[0])
        assert out["first_logit_change_from_last_option"] > 0, "R1: the option block is not bidirectional"
    if readout.name == "R3":
        out["packed_vs_separate_fp32"] = r3_packing(fp32_model or model, readout, items)
        out["reversed_fp32"] = r3_reversal(fp32_model or model, readout, choices)
        out["reversed_fp16"] = r3_reversal(model, readout, choices)
        assert out["packed_vs_separate_fp32"] < 1e-3, out
        assert out["reversed_fp32"] < 1e-3, out
        assert out["reversed_fp16"] < 0.1, out
    return out
