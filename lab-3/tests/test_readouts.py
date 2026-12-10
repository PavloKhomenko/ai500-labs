import pytest
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from lab3.common import load_config
from lab3.part2.checks import r1_sees_later_options, r3_packing, r3_reversal
from lab3.part2.readouts import MarkerReadout, YesNoReadout


def opt(name, description=None):
    return {"name": name, "description": description}


ITEMS = [
    {"id": "a", "type": "choice", "state": "I lost my card yesterday.", "question": "Which intent?", "gold": 1,
     "options": [opt("card arrival"), opt("lost or stolen card"), opt("exchange rate"), opt("top up failed")]},
    {"id": "b", "type": "choice", "state": "Short.", "question": "Pick one.", "gold": 0,
     "options": [opt("x", "the first option, longer"), opt("y", "second"), opt("z", "third")]},
    {"id": "c", "type": "noul", "state": "The user asks for a refund.", "question": "Is it a complaint?", "gold": 1,
     "options": [opt("no", "it is not"), opt("yes", "it is")]},
]


@pytest.fixture(scope="module")
def setup():
    p2 = load_config()["part2"]
    tok = AutoTokenizer.from_pretrained(p2["backbone"], revision=p2["backbone_revision"])
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
                         attn_implementation="sdpa")
    return tok, Qwen3ForCausalLM(config).eval()


def test_r1_mask(setup):
    tok, model = setup
    r1 = MarkerReadout(tok, 64, 0.5)
    e = r1.encode(ITEMS[0])
    m = r1.mask(e)
    s = e["block"]
    assert not m[:s, s:].any() and torch.equal(m[:s, :s], torch.ones(s, s, dtype=torch.bool).tril())
    assert m[s:].all()
    assert [e["ids"][i] for i in e["markers"]] == [r1.marker] * 4
    assert r1_sees_later_options(model, r1, ITEMS[0]) > 1e-4
    assert r1.check_batching(model, ITEMS) < 1e-4


def test_r3_mask_and_positions(setup):
    tok, _ = setup
    r3 = YesNoReadout(tok)
    e = r3.encode(ITEMS[0])
    m, s = r3.mask(e), e["state"]
    for k, (a, b) in enumerate(e["segments"]):
        assert e["positions"][a] == s and e["positions"][b - 1] == s + b - a - 1
        assert m[a:b, :s].all() and not m[a:b, s:a].any() and not m[a:b, b:].any()
        assert e["answers"][k] == b - 1


def test_r3_packed_equals_separate_and_order_invariant(setup):
    tok, model = setup
    r3 = YesNoReadout(tok)
    assert r3_packing(model, r3, ITEMS) < 1e-3
    assert r3_reversal(model, r3, ITEMS[:2]) < 1e-4
    assert r3.check_batching(model, ITEMS) < 1e-4


def test_r3_targets(setup):
    tok, _ = setup
    gold = YesNoReadout(tok).gold(ITEMS, "cpu")
    assert gold.tolist() == [[0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
