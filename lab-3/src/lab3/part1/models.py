"""Both Part 1 models in fp16, their tokenizers and the chat prompt shared by them.

Fast-dLLM v2 is the Qwen2.5-1.5B-Instruct vocabulary plus one mask token, so after the explicit system turn
both tokenizers give the same prompt text and the same token ids (`check_same_prompt`).
"""
import torch

IM_END = 151645
MASK = 151665
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizers(cfg):
    """(parent tokenizer, diffusion tokenizer)."""
    from transformers import AutoTokenizer

    return (AutoTokenizer.from_pretrained(cfg["parent"]),
            AutoTokenizer.from_pretrained(cfg["diffusion"], trust_remote_code=True))


def load_parent(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["parent"])
    model = AutoModelForCausalLM.from_pretrained(cfg["parent"], torch_dtype=DTYPES[cfg["dtype"]])
    return model.to(device()).eval(), tok


def load_diffusion(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["diffusion"], trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(cfg["diffusion"], torch_dtype=DTYPES[cfg["dtype"]],
                                                 trust_remote_code=True)
    return model.to(device()).eval(), tok


def chat_text(tok, messages):
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def prompt_ids(tok, messages):
    return tok(chat_text(tok, messages), add_special_tokens=False).input_ids


def check_same_prompt(tok_a, tok_b, messages):
    """Same chat text and same token ids for both tokenizers; raises otherwise."""
    a, b = chat_text(tok_a, messages), chat_text(tok_b, messages)
    assert a == b, f"chat templates differ:\n{a!r}\n{b!r}"
    assert prompt_ids(tok_a, messages) == prompt_ids(tok_b, messages), "token ids differ"
    return a


def answer_tokens(ids):
    """Answer token ids up to the first <|im_end|> (excluded) and whether the row stopped there."""
    ids = list(ids)
    if IM_END in ids:
        return ids[:ids.index(IM_END)], True
    return ids, False


class ForwardCounter:
    """Counts forward calls of a module (put it on `diff.model`: Fast-dLLM's generate calls forward directly)."""

    def __init__(self, module):
        self.n = 0
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, *args):
        self.n += 1

    def remove(self):
        self.handle.remove()
