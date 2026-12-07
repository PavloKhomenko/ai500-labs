"""Batched block-diffusion sampler for Fast-dLLM v2 with four unmasking rules.

A batched copy of the model's own `generate` (temperature 0, use_block_cache=False):
- the prompt is cut at the last multiple of `block_size`; that prefix is encoded once into the key-value cache
  (block-causal mask). If the prompt ends exactly on a block boundary, the prefill also gives the first answer token.
- the current block (prompt tail or the token from the previous block, then masks up to the block end) is fed in full
  every pass with the cache. Position i is predicted by the logit at i - 1 (the logit at 0 for position 0).
- only the first sub-block (`small_block_size` positions) that still has masks is unmasked, by the rule:
    threshold       every masked position with top-1 probability > tau, and always the most confident one
    low_confidence  the k masked positions with the largest top-1 probability
    margin          the k masked positions with the largest gap between the top two probabilities
    random          k masked positions uniformly at random (one seeded generator per problem)
  committed positions take their top-1 token.
- a block without masks gets one more pass that writes it into the cache and gives the next token (the logit at the
  last position), which opens the next block.
- a row stops once it holds <|im_end|> with no mask before it, or after `max_blocks` blocks
  (the reference runs max_new_tokens // block_size blocks); with max_blocks=None it runs until max_new_tokens.

Every row follows exactly the steps the single-prompt sampler would take for it. Rows of different lengths share one
forward call: each row has its own positions, its own cache length (cache slots are right-padded and masked out) and
its own sub-block. Finished rows leave the batch. A batch of 1 has no padding and uses the reference mask unchanged.
Deviation: a prompt of exactly block_size tokens is prefilled like longer aligned prompts (the reference skips it).
"""
import torch
from transformers.cache_utils import DynamicCache

from .models import IM_END, MASK, answer_tokens

RULES = ("threshold", "low_confidence", "margin", "random")


def problem_seed(seed, problem):
    """Seed of the random rule's generator for one problem (problem: its integer id in the dataset)."""
    return seed * 100_000 + problem


class _Row:
    def __init__(self, prompt, block_size, seed, trace):
        self.prompt = list(prompt)
        self.L = len(prompt)
        self.start = self.L // block_size * block_size
        self.tokens = self.prompt[:self.start]
        self.passes = 0
        self.blocks = 0
        self.answer = None
        self.gen = torch.Generator().manual_seed(seed) if seed is not None else None
        self.trace = [] if trace else None

    def stop_reached(self, block):
        """<|im_end|> among the answer positions of the block with no mask before it."""
        seg = block[max(self.L - self.start, 0):]
        if IM_END not in seg:
            return False
        return MASK not in seg[:seg.index(IM_END)]


def _forward(model, ids, pos, cache, mask, block_size):
    """Model forward with our attention mask in place of the model's block mask (it ignores attention_mask)."""
    inner = model.model
    inner.eval_mask = lambda *args, **kwargs: mask
    try:
        return model(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True,
                     update_past_key_values=True, block_size=block_size).logits
    finally:
        del inner.eval_mask


def _select(rule, value, p, x1, masked, gens):
    """Boolean (n, s): which masked positions of the sub-block to commit."""
    n, s = masked.shape
    conf = torch.gather(p, -1, x1[..., None]).squeeze(-1)
    conf = torch.where(masked, conf, -torch.inf)
    rows = torch.arange(n, device=p.device)
    if rule == "threshold":
        sel = conf > value
        sel[rows, conf.argmax(dim=-1)] = True
        return sel & masked, conf
    if rule == "low_confidence":
        score = conf
    elif rule == "margin":
        top2 = p.topk(2, dim=-1).values.float()
        score = torch.where(masked, top2[..., 0] - top2[..., 1], -torch.inf)
    elif rule == "random":
        score = torch.stack([torch.rand(s, generator=g) for g in gens]).to(p.device)
        score = torch.where(masked, score, -torch.inf)
    else:
        raise ValueError(f"unknown rule {rule!r}, expected one of {RULES}")
    order = torch.sort(score, dim=-1, descending=True, stable=True).indices
    rank = torch.empty_like(order).scatter_(-1, order, torch.arange(s, device=p.device).expand(n, s))
    return (rank < int(value)) & masked, conf


@torch.no_grad()
def generate(model, prompts, rule="threshold", value=0.9, max_new_tokens=512, block_size=32, small_block_size=8,
             seeds=None, max_blocks=None, trace=False):
    """Sample all prompts (lists of token ids) as one batch.

    value: tau for "threshold", k for the other rules. seeds: one int per prompt (needed for "random").
    Returns (rows, stats): rows in input order as {'ids', 'n_tokens', 'stopped', 'cut', 'passes', 'trace'},
    where ids are the answer tokens up to the first <|im_end|> (excluded), cut at max_new_tokens (with max_blocks set,
    the reference length rule applies instead and an answer can be one token longer), and passes counts
    the forward calls while the row was unfinished, the prefill included; stats = {'calls': batched forward calls}.
    """
    assert rule in RULES, rule
    if rule == "random":
        assert seeds is not None and len(seeds) == len(prompts), "random rule needs one seed per prompt"
    dev, bs, sbs = model.device, block_size, small_block_size
    cfg = model.config
    n_kv, head_dim = cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
    rows = [_Row(p, bs, None if seeds is None else seeds[i], trace) for i, p in enumerate(prompts)]
    calls = 0

    n = len(rows)
    cap = max(r.L for r in rows) + max_new_tokens + 2 * bs
    K = [torch.zeros(n, n_kv, cap, head_dim, dtype=model.dtype, device=dev) for _ in range(cfg.num_hidden_layers)]
    V = [torch.zeros_like(k) for k in K]
    X = torch.full((n, bs), MASK, dtype=torch.long, device=dev)
    for j, r in enumerate(rows):
        tail = r.prompt[r.start:]
        X[j, :len(tail)] = torch.tensor(tail, device=dev)

    pre = [j for j, r in enumerate(rows) if r.start > 0]
    if pre:
        lens = torch.tensor([rows[j].start for j in pre], device=dev)
        width = int(lens.max())
        ids = torch.full((len(pre), width), IM_END, dtype=torch.long, device=dev)
        for a, j in enumerate(pre):
            ids[a, :rows[j].start] = torch.tensor(rows[j].prompt[:rows[j].start], device=dev)
        pos = torch.arange(width, device=dev).expand(len(pre), width)
        mask = model.model.eval_mask(width, bs, 0).to(dev)
        valid = torch.arange(width, device=dev)[None] < lens[:, None]
        if not valid.all():
            mask = mask[None, None] & valid[:, None, None, :]
        cache = DynamicCache()
        logits = _forward(model, ids, pos, cache, mask, bs)
        calls += 1
        for layer in range(cfg.num_hidden_layers):
            k, v = cache[layer]
            K[layer][pre, :, :width] = k
            V[layer][pre, :, :width] = v
        for a, j in enumerate(pre):
            r = rows[j]
            r.passes += 1
            if r.L == r.start:
                X[j, 0] = logits[a, r.start - 1].argmax()
                if trace:
                    t2 = torch.softmax(logits[a, r.start - 1], dim=-1).topk(2).values.float().tolist()
                    r.trace.append({"kind": "prefill", "pass": r.passes, "block_start": r.start,
                                    "token": int(X[j, 0]), "top1": t2[0], "top2": t2[1]})
        del logits, cache

    active = list(range(n))
    while active:
        Xl = X.tolist()
        keep = []
        for j, ri in enumerate(active):
            r = rows[ri]
            if r.answer is None and r.stop_reached(Xl[j]):
                r.answer = (r.tokens + Xl[j])[r.L:]
            if r.answer is None:
                keep.append(j)
        if len(keep) < len(active):
            idx = torch.tensor(keep, dtype=torch.long, device=dev)
            X = X[idx]
            K = [k[idx] for k in K]
            V = [v[idx] for v in V]
            active = [active[j] for j in keep]
            Xl = [Xl[j] for j in keep]
        if not active:
            break

        m = len(active)
        starts = torch.tensor([rows[ri].start for ri in active], device=dev)
        top = int(starts.max())
        cache = DynamicCache()
        if top > 0:
            for layer in range(cfg.num_hidden_layers):
                cache.update(K[layer][:, :, :top], V[layer][:, :, :top], layer)
        pos = starts[:, None] + torch.arange(bs, device=dev)
        mask = model.model.eval_mask(bs, bs, top).to(dev)
        valid = torch.cat([torch.arange(top, device=dev)[None] < starts[:, None],
                           torch.ones(m, bs, dtype=torch.bool, device=dev)], dim=1)
        if not valid.all():
            mask = mask[None, None] & valid[:, None, None, :]
        logits = _forward(model, X, pos, cache, mask, bs)
        calls += 1

        commit = [j for j in range(m) if MASK not in Xl[j]]
        denoise = [j for j in range(m) if MASK in Xl[j]]
        for j in range(m):
            rows[active[j]].passes += 1

        for j in commit:
            r = rows[active[j]]
            for layer in range(cfg.num_hidden_layers):
                k, v = cache[layer]
                K[layer][j, :, r.start:r.start + bs] = k[j, :, top:top + bs]
                V[layer][j, :, r.start:r.start + bs] = v[j, :, top:top + bs]
            nxt = int(logits[j, -1].argmax())
            if trace:
                t2 = torch.softmax(logits[j, -1], dim=-1).topk(2).values.float().tolist()
                r.trace.append({"kind": "block_end", "pass": r.passes, "block_start": r.start, "token": nxt,
                                "top1": t2[0], "top2": t2[1]})
            r.tokens += Xl[j]
            r.start += bs
            r.blocks += 1
            X[j] = MASK
            X[j, 0] = nxt
            done = r.blocks >= max_blocks if max_blocks is not None else len(r.tokens) + 1 - r.L >= max_new_tokens
            if done:
                r.answer = (r.tokens + [nxt])[r.L:]

        if denoise:
            d = torch.tensor(denoise, device=dev)
            first = torch.tensor([Xl[j].index(MASK) // sbs * sbs for j in denoise], device=dev)
            cols = first[:, None] + torch.arange(sbs, device=dev)
            src = (cols - 1).clamp(min=0)
            sub = logits[d[:, None], src]
            p = torch.softmax(sub, dim=-1)
            x1 = p.argmax(dim=-1)
            block = X[d]
            masked = torch.gather(block, 1, cols) == MASK
            gens = [rows[active[j]].gen for j in denoise]
            sel, conf = _select(rule, value, p, x1, masked, gens)
            new = torch.where(sel, x1, torch.gather(block, 1, cols))
            X[d[:, None], cols] = new
            if trace:
                top2 = p.topk(2, dim=-1).values.float()
                for a, j in enumerate(denoise):
                    r = rows[active[j]]
                    r.trace.append({"kind": "denoise", "pass": r.passes, "block_start": r.start, "cols": cols[a].tolist(),
                                    "masked": masked[a].tolist(), "conf": conf[a].float().tolist(),
                                    "top1": top2[a, :, 0].tolist(), "top2": top2[a, :, 1].tolist(),
                                    "token": x1[a].tolist(), "commit": sel[a].tolist()})
        del logits, cache

    out = []
    for r in rows:
        ids, stopped = answer_tokens(r.answer)
        if max_blocks is None:
            ids = ids[:max_new_tokens]
        assert MASK not in ids, "mask token left in an answer"
        out.append({"ids": ids, "n_tokens": len(ids), "stopped": stopped, "cut": not stopped,
                    "passes": r.passes, "trace": r.trace})
    return out, {"calls": calls}


def generate_texts(model, tok, conversations, rule, value, cfg, batch_size=16, seeds=None, max_blocks=None):
    """Chat conversations in, answers out (input order), batched by prompt length like the parent baseline.

    cfg is the part1 config. Returns ([{'n_tokens', 'stopped', 'cut', 'passes', 'text'}], {'calls'}).
    """
    from .models import prompt_ids

    prompts = [prompt_ids(tok, m) for m in conversations]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out, calls = [None] * len(prompts), 0
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        rows, stats = generate(model, [prompts[i] for i in idx], rule, value, cfg["max_new_tokens"],
                               cfg["block_size"], cfg["small_block_size"],
                               None if seeds is None else [seeds[i] for i in idx], max_blocks)
        calls += stats["calls"]
        for i, r in zip(idx, rows):
            out[i] = {k: r[k] for k in ("n_tokens", "stopped", "cut", "passes")}
            out[i]["text"] = tok.decode(r["ids"], skip_special_tokens=True)
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return out, {"calls": calls}
