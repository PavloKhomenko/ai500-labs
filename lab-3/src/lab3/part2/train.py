import hashlib
import json
import math
import time

import torch
import wandb


def epoch_order(n, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()


def lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


class GradientCheck:
    def __init__(self, model, readout):
        self.weights = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.weights |= {f"head.{n}": p for n, p in readout.named_parameters()}
        self.reports = []

    @property
    def done(self):
        return len(self.reports) == 2

    def run(self, step):
        first, problems, biases = not self.reports, [], {}
        for name, p in self.weights.items():
            size = 0.0 if p.grad is None else p.grad.abs().max().item()
            if name.endswith("bias"):
                biases[name] = size
            elif not (first and "lora_A" in name) and not (math.isfinite(size) and size > 0):
                problems.append(name)
        self.reports.append({"step": step, "problems": problems, "biases": biases})
        if problems:
            raise RuntimeError(f"step {step}: no finite non-zero gradient in {len(problems)} weights: {problems[:5]}")


class DecisionTrainer:
    def __init__(self, cfg):
        self.tc = cfg["train"]

    def optimizer(self, model, readout):
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "base_lr": self.tc["lr"]}]
        if list(readout.parameters()):
            groups.append({"params": list(readout.parameters()), "base_lr": self.tc["head_lr"]})
        return torch.optim.AdamW(groups, lr=self.tc["lr"], weight_decay=self.tc["weight_decay"])

    def train(self, model, readout, items, seed, run_dir, max_steps=None, micro_batch=None):
        tc, device = self.tc, model.device
        size, micro = tc["batch_size"], micro_batch or tc["micro_batch"]
        order = epoch_order(len(items), seed)
        total = math.ceil(len(items) / size)
        steps, warmup = min(total, max_steps or total), max(1, round(tc["warmup_frac"] * total))
        params = [p for m in (model, readout) for p in m.parameters() if p.requires_grad]
        opt = self.optimizer(model, readout)
        scaler = torch.amp.GradScaler(device.type, init_scale=tc["init_scale"], enabled=device.type == "cuda")
        check, history, skipped, start = GradientCheck(model, readout), [], [], time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        readout.train()
        for step in range(steps):
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_factor(step, warmup, total)
            batch = [(readout.encode(items[i]), items[i]["gold"]) for i in order[step * size:(step + 1) * size]]
            batch.sort(key=lambda x: len(x[0]["ids"]))       # less padding; the step still has the same items
            loss_sum = 0.0
            for i in range(0, len(batch), micro):
                encoded, gold = zip(*batch[i:i + micro])
                losses = readout.loss(readout(model, encoded), encoded, torch.tensor(gold, device=device))
                loss = losses.sum() / len(batch)
                scaler.scale(loss).backward()
                loss_sum += loss.item()
            scaler.unscale_(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, tc["max_grad_norm"]).item()
            if not math.isfinite(grad_norm):                  # the scaler skips this step and lowers the scale
                skipped.append(step)
                if not scaler.is_enabled():
                    raise RuntimeError(f"step {step}: non-finite gradient without a GradScaler")
            elif not check.done:
                check.run(step)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            history.append({"step": step, "loss": loss_sum, "grad_norm": grad_norm, "lr": opt.param_groups[0]["lr"],
                            "scale": scaler.get_scale(), "seconds": time.time() - start})
            if wandb.run:
                wandb.log({f"train/{k}": v for k, v in history[-1].items()}, step=step)
        if steps == total and not check.done:
            raise RuntimeError("the gradient check did not finish: too many skipped steps")
        summary = {
            "readout": readout.name, "seed": seed, "steps": steps, "steps_per_epoch": total, "skipped_steps": skipped,
            "order_sha1": hashlib.sha1(json.dumps([items[i]["id"] for i in order]).encode()).hexdigest(),
            "micro_batch": micro, "params_trainable": sum(p.numel() for p in params),
            "params_total": sum(p.numel() for m in (model, readout) for p in m.parameters()),
            "gradient_checks": check.reports, "train_seconds": time.time() - start,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None}
        self.save(model, readout, run_dir, history, summary)
        return history, summary

    def save(self, model, readout, run_dir, history, summary):
        run_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(run_dir / "adapter")
        torch.save(readout.state_dict(), run_dir / "head.pt")
        (run_dir / "history.json").write_text(json.dumps(history))
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
