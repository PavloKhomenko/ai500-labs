"""The batched sampler against the model's own generate, on a tiny random Fast-dLLM v2 in fp32 on the CPU.

Uses the model's remote code (downloaded once from the Hub, no weights). The real-model checks of step 3 run on the GPU.
"""
import pytest
import torch

from lab3.common import load_config
from lab3.part1.models import IM_END, MASK
from lab3.part1.sampler import generate

NEW = 96


@pytest.fixture(scope="module")
def model():
    try:
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(load_config()["part1"]["diffusion"], trust_remote_code=True)
    except OSError:
        pytest.skip("Fast-dLLM v2 remote code not reachable")
    cfg.update(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, layer_types=["full_attention"] * 2, tie_word_embeddings=False))
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        m.model.embed_tokens.weight.mul_(30)
        m.lm_head.weight.normal_(0, 1, generator=torch.Generator().manual_seed(5))
        m.lm_head.weight[IM_END] *= 2.0
        m.lm_head.weight[MASK:] = 0
    return m


@pytest.fixture(scope="module")
def prompts():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, 150000, (n,), generator=g).tolist() for n in (20, 45, 64, 77)]


def reference(model, prompt, tau):
    out = model.generate(torch.tensor([prompt]), max_new_tokens=NEW, threshold=tau, small_block_size=8,
                         use_block_cache=False, temperature=0)[0, len(prompt):].tolist()
    return out[:out.index(IM_END)] if IM_END in out else out


@pytest.mark.parametrize("tau", [0.9, 0.3, 1.0])
def test_threshold_matches_reference(model, prompts, tau):
    stopped = []
    for p in prompts:
        rows, _ = generate(model, [p], "threshold", tau, NEW, max_blocks=NEW // 32)
        assert rows[0]["ids"] == reference(model, p, tau)
        stopped.append(rows[0]["stopped"])
    if tau == 0.9:
        assert any(stopped) and not all(stopped)


def test_low_confidence_1_is_tau_1(model, prompts):
    for p in prompts:
        a, _ = generate(model, [p], "threshold", 1.0, NEW)
        b, _ = generate(model, [p], "low_confidence", 1, NEW)
        assert a[0]["ids"] == b[0]["ids"] and a[0]["passes"] == b[0]["passes"]


@pytest.mark.parametrize("rule,value", [("threshold", 0.5), ("low_confidence", 2), ("margin", 4), ("random", 2)])
def test_batch_equals_one_by_one(model, prompts, rule, value):
    seeds = list(range(len(prompts)))
    batch, stats = generate(model, prompts, rule, value, NEW, seeds=seeds)
    for p, s, b in zip(prompts, seeds, batch):
        single, _ = generate(model, [p], rule, value, NEW, seeds=[s])
        assert b["ids"] == single[0]["ids"] and b["passes"] == single[0]["passes"]
    assert stats["calls"] == max(b["passes"] for b in batch)
    if rule != "threshold":
        k = int(value)
        assert all(b["n_tokens"] / b["passes"] <= k + 1e-9 for b in batch)
