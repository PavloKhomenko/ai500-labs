import math

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

LETTERS = "ABCDEFGH"


def option_text(o):
    return f"{o['name']}: {o['description']}" if o["description"] else o["name"]


class Backbone:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.source = {"pretrained_model_name_or_path": cfg["backbone"], "revision": cfg["backbone_revision"]}
        self.tok = AutoTokenizer.from_pretrained(**self.source)

    def load(self):
        model = AutoModelForCausalLM.from_pretrained(**self.source, torch_dtype=self.dtype).to(self.device)
        model.config.use_cache = False
        return model.requires_grad_(False).eval()

    def with_lora(self):
        lora, model = self.cfg["lora"], self.load()
        if self.cfg["train"]["grad_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                                 target_modules=lora["targets"], task_type="CAUSAL_LM"))
        assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
        return model

    def load_trained(self, readout, run_dir):
        readout.load_state_dict(torch.load(run_dir / "head.pt", map_location=self.device))
        return PeftModel.from_pretrained(self.load(), run_dir / "adapter").eval()


class Readout(nn.Module):
    name = None
    link = "softmax"      # how calibration turns logits into probabilities; "sigmoid" for R3

    def __init__(self, tok):
        super().__init__()
        self.tok = tok

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def state_ids(self, item):
        return self.ids(f"<|im_start|>user\n{item['state']}\n\n{item['question']}\n")

    def encode(self, item):
        raise NotImplementedError

    def score(self, model, h, batch):
        raise NotImplementedError

    def inputs(self, encoded):
        n = max(len(e["ids"]) for e in encoded)
        return {"input_ids": torch.tensor([e["ids"] + [self.tok.pad_token_id] * (n - len(e["ids"])) for e in encoded]),
                "attention_mask": torch.tensor([[1] * len(e["ids"]) + [0] * (n - len(e["ids"])) for e in encoded])}

    def forward(self, model, encoded):
        device = model.device
        inputs = {k: v.to(device) for k, v in self.inputs(encoded).items()}
        base = model.get_base_model() if isinstance(model, PeftModel) else model
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            h = base.model(**inputs, use_cache=False).last_hidden_state
        with torch.autocast(device.type, enabled=False):      # heads and softmax in fp32
            return self.score(base, h.float(), encoded)

    def mask_unused(self, logits, encoded):
        n = torch.tensor([e["n_logits"] for e in encoded], device=logits.device)
        return logits.masked_fill(torch.arange(logits.shape[1], device=logits.device) >= n[:, None], -torch.inf)

    def loss(self, logits, encoded, gold):
        """Loss of every item, (B,)."""
        return F.cross_entropy(self.mask_unused(logits, encoded), gold, reduction="none")

    def extras(self, model, encoded):
        return [{} for _ in encoded]

    @torch.no_grad()
    def check_batching(self, model, items):
        encoded = [self.encode(x) for x in items]
        assert len({len(e["ids"]) for e in encoded}) > 1, "the items need different lengths"
        batch, worst = self(model, encoded), 0.0
        normalise = (lambda z: z.log_softmax(-1)) if self.link == "softmax" else F.logsigmoid
        for row, e in zip(batch, encoded):
            single = self(model, [e])[0]
            k = e["n_logits"]
            worst = max(worst, (normalise(row[:k]) - normalise(single[:k])).abs().max().item())
        return worst


class LetterReadout(Readout):
    name = "R0"

    def __init__(self, tok):
        super().__init__(tok)
        self.answer_ids = {t: self.single_id(t) for t in [*LETTERS, "yes", "no"]}

    def single_id(self, text):
        ids = self.ids(text)
        assert len(ids) == 1, (text, ids)
        return ids[0]

    def encode(self, item):
        options = [option_text(o) for o in item["options"]]
        if item["type"] == "noul":
            answers, instruction = [o["name"] for o in item["options"]], "Reply with yes or no only, in lowercase."
        else:
            answers, instruction = LETTERS[:len(options)], "Reply with one letter only."
            options = [f"{letter}. {text}" for letter, text in zip(answers, options)]
        content = "\n".join([item["state"], "", item["question"], *options, "", instruction])
        text = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
        return {"ids": self.ids(text), "n_logits": len(options), "answers": [self.answer_ids[a] for a in answers]}

    def score(self, model, h, encoded):
        last = torch.stack([h[i, len(e["ids"]) - 1] for i, e in enumerate(encoded)])
        vocab = F.linear(last, model.lm_head.weight.float())
        self.vocab_logp = vocab.log_softmax(-1)
        k = max(e["n_logits"] for e in encoded)
        index = torch.tensor([e["answers"] + [0] * (k - e["n_logits"]) for e in encoded], device=h.device)
        return vocab.gather(1, index)

    def extras(self, model, encoded):
        top = self.vocab_logp.argmax(-1).tolist()
        return [{"answer_mass": self.vocab_logp[i, e["answers"]].exp().sum().item(), "top_token": self.tok.decode(top[i])}
                for i, e in enumerate(encoded)]


class PointerReadout(Readout):
    name = "R2"

    def __init__(self, tok, hidden_size, dim, init_std):
        super().__init__(tok)
        self.open, self.close, self.decide = tok.convert_tokens_to_ids(["<|box_start|>", "<|box_end|>", "<|fim_suffix|>"])
        self.query, self.key = nn.Linear(hidden_size, dim), nn.Linear(hidden_size, dim)
        for layer in (self.query, self.key):
            nn.init.normal_(layer.weight, std=init_std)
            nn.init.zeros_(layer.bias)

    def encode(self, item):
        ids, closing = self.state_ids(item), []
        for o in item["options"]:
            ids = ids + [self.open] + self.ids(option_text(o)) + [self.close]
            closing.append(len(ids) - 1)
        return {"ids": ids + [self.decide], "n_logits": len(closing), "closing": closing}

    def score(self, model, h, encoded):
        rows = torch.arange(len(encoded), device=h.device)
        k = max(e["n_logits"] for e in encoded)
        closing = torch.tensor([e["closing"] + [0] * (k - e["n_logits"]) for e in encoded], device=h.device)
        decision = torch.tensor([len(e["ids"]) - 1 for e in encoded], device=h.device)
        q, keys = self.query(h[rows, decision]), self.key(h[rows[:, None], closing])
        return torch.einsum("bd,bkd->bk", q, keys) / math.sqrt(q.shape[-1])
