"""One scoring rule for both models: GSM8K answer extraction and comparison, HumanEval code extraction.

GSM8K: the content of the last \\boxed{...}, otherwise the last number of the answer; prediction and gold are
compared as numbers after removing thousands separators, currency signs, percent signs and units.
HumanEval: the first fenced Python block of the answer, otherwise the whole answer.
"""
import re

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?![\d])")
FRAC = re.compile(r"\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}")
FENCED = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


def last_boxed(text):
    """Content of the last \\boxed{...} (or \\fbox{...}) with balanced braces, or None."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def drop_thousands(s):
    return THOUSANDS.sub(lambda m: m.group(1).replace(",", ""), s)


def to_number(s):
    """A number from a short answer string ('\\$1,200', '20\\%', '18 \\text{ dollars}', '\\frac{3}{4}'), or None."""
    if s is None:
        return None
    s = FRAC.sub(lambda m: str(float(m.group(1)) / float(m.group(2))), s)
    s = re.sub(r"\\text\{[^{}]*\}|\\mathrm\{[^{}]*\}", " ", s)
    s = s.replace("\\$", " ").replace("$", " ").replace("\\%", " ").replace("%", " ")
    s = s.replace("\\,", "").replace("\\!", "").replace("{,}", ",")
    s = drop_thousands(s)
    nums = NUMBER.findall(s)
    return float(nums[-1]) if nums else None


def extract_answer(text):
    """Predicted GSM8K answer as a float, or None when the answer contains no number."""
    boxed = to_number(last_boxed(text))
    if boxed is not None:
        return boxed
    nums = NUMBER.findall(drop_thousands(text))
    return float(nums[-1]) if nums else None


def gold_answer(solution):
    """Gold GSM8K answer: the number after '####'."""
    return to_number(solution.split("####")[-1])


def is_correct(pred, gold, tol=1e-6):
    return pred is not None and gold is not None and abs(pred - gold) <= tol * max(1.0, abs(gold))


def extract_code(text):
    """HumanEval: the first fenced Python block, otherwise the whole answer."""
    m = FENCED.search(text)
    return m.group(1) if m else text
