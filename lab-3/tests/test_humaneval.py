import pytest

from lab3.part1.models import IM_END, answer_tokens
from lab3.part1.scoring import extract_code

humaneval = pytest.importorskip("lab3.part1.humaneval")
try:
    humaneval._harness()
except ImportError:
    pytest.skip("official HumanEval harness not installed", allow_module_level=True)


@pytest.fixture(scope="module")
def problems():
    from lab3.common import load_config
    from lab3.part1.data import load_humaneval

    return load_humaneval(load_config()["part1"])


def test_answer_tokens():
    assert answer_tokens([5, 6, IM_END, 7]) == ([5, 6], True)
    assert answer_tokens([5, 6]) == ([5, 6], False)
    assert answer_tokens([IM_END]) == ([], True)


def test_reference_solutions_pass(problems):
    full = [extract_code(f"Here it is:\n```python\n{p['prompt']}{p['canonical_solution']}```\nDone.") for p in problems]
    assert all(r["passed"] for r in humaneval.run_tests(problems, full))
    body = [p["canonical_solution"] for p in problems]
    assert all(r["passed"] for r in humaneval.run_tests(problems, body))


def test_wrong_solution_fails(problems):
    p = problems[0]
    code = f"def {p['entry_point']}(*args, **kwargs):\n    return None\n"
    assert not humaneval.run_tests([p], [code])[0]["passed"]
