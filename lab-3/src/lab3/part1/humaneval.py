"""HumanEval pass@1 with the official harness (github.com/openai/human-eval, `check_correctness`).

The harness runs `prompt + completion + test + check(entry_point)`. The models are asked for the complete
function, so when the extracted code defines `entry_point` it follows the prompt as a redefinition (the prompt's
imports stay in scope); otherwise the code is taken as the function body.
Model-written code is executed: run it only on a disposable machine such as a Kaggle session.
"""
import os
import sys

HARNESS_COMMIT = "b9453e8f1865df0a0057a1383767caa400acfbcf"


def _harness():
    path = os.environ.get("HUMAN_EVAL_DIR")
    if path and path not in sys.path:
        sys.path.insert(0, path)
    try:
        from human_eval.execution import check_correctness
    except ImportError as e:
        raise ImportError("official HumanEval harness not found: run `bash scripts/part1.sh setup` "
                          "or set HUMAN_EVAL_DIR to a clone of github.com/openai/human-eval") from e
    return check_correctness


def harness_completion(problem, code):
    if f"def {problem['entry_point']}(" in code:
        return "\n" + code + "\n"
    return code + "\n"


def run_tests(problems, codes, timeout=3.0):
    """[{'task_id', 'passed', 'result'}] for each problem and its extracted code, in the given order."""
    check_correctness = _harness()
    out = []
    for problem, code in zip(problems, codes, strict=True):
        r = check_correctness(problem, harness_completion(problem, code), timeout)
        out.append({"task_id": problem["task_id"], "passed": r["passed"], "result": r["result"]})
    return out
