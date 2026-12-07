"""Answer-extraction cases; run with `python -m pytest tests` (no GPU needed)."""
from lab3.part1.scoring import extract_answer, extract_code, gold_answer, is_correct, last_boxed


def test_boxed_plain_and_last_wins():
    assert extract_answer("so \\boxed{12} ... final answer \\boxed{18}") == 18


def test_boxed_nested_braces():
    assert last_boxed("is \\(\\boxed{\\frac{3}{4}}\\).") == "\\frac{3}{4}"
    assert extract_answer("\\boxed{\\frac{3}{4}}") == 0.75
    assert extract_answer("\\boxed{20 \\text{ cups}}") == 20


def test_currency_percent_thousands():
    assert extract_answer("\\boxed{\\$1,200}") == 1200
    assert extract_answer("\\boxed{20\\%}") == 20
    assert extract_answer("\\boxed{70,000}") == 70000
    assert extract_answer("\\boxed{70{,}000}") == 70000
    assert extract_answer("\\boxed{18 \\text{ dollars}}") == 18


def test_fallback_last_number():
    assert extract_answer("She earns $1,234.50 per week, so 3 weeks give 3703.5") == 3703.5
    assert extract_answer("The total is 5, 6 or 7") == 7
    assert extract_answer("no number here") is None


def test_cut_inside_box_falls_back():
    assert extract_answer("the answer is 42 so \\boxed{4") == 4


def test_negative_and_decimal():
    assert extract_answer("\\boxed{-3}") == -3
    assert extract_answer("\\boxed{2.50}") == 2.5


def test_gold_and_compare():
    gold = gold_answer("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 1,072")
    assert gold == 1072
    assert is_correct(1072.0, gold) and not is_correct(1071.0, gold) and not is_correct(None, gold)


def test_extract_code():
    answer = "Here it is:\n```python\ndef f(x):\n    return x + 1\n```\nand a second block\n```python\npass\n```"
    assert extract_code(answer) == "def f(x):\n    return x + 1\n"
    assert extract_code("def f(x):\n    return x") == "def f(x):\n    return x"
