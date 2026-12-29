"""Verifier rewards (dga/tasks.py): d1's parsers on text tasks, unit-test execution on code, the format term."""
from conftest import require_d1

require_d1()

from dga import tasks  # noqa: E402


def _ans(body):
    return f"some reasoning</reasoning><answer>{body}</answer><|eot_id|>"


def test_gsm8k_and_math_correctness():
    items = [{"question": "q1", "gt": 72.0}, {"question": "q2", "gt": 72.0}]  # gt as Parser.extract_answer_gsm8k
    assert tasks.score("gsm8k", items, [_ans(r"\boxed{72}"), _ans(r"\boxed{71}")]) == [1.0, 0.0]
    items = [{"question": "q", "gt": r"\frac{1}{2}"}] * 2
    assert tasks.score("math", items, [_ans(r"\boxed{\frac12}"), _ans(r"\boxed{2}")]) == [1.0, 0.0]


def test_countdown_requires_valid_equation():
    items = [{"question": "q", "gt": [[3, 5, 7], 22]}] * 3
    gens = [_ans(r"\boxed{3*5+7}"), _ans(r"\boxed{3+5+7}"), _ans(r"\boxed{3*5+7+7}")]  # ok, wrong value, 7 twice
    assert tasks.score("countdown", items, gens) == [1.0, 0.0, 0.0]


def test_sudoku_cell_accuracy():
    puzzle, sol = "0000000000000000", "1234341221434321"
    items = [{"question": f"Solve the following Sudoku puzzle: {puzzle}\n", "gt": sol}] * 2
    half = sol[:8] + "".join("1" if c != "1" else "2" for c in sol[8:])
    assert tasks.score("sudoku", items, [_ans(sol), _ans(half)]) == [1.0, 0.5]


def test_code_reward_runs_unit_tests():
    tests = "from solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    items = [{"question": "q", "gt": {"tests": tests}}] * 4
    gens = ["```python\ndef add(a, b):\n    return a + b\n```",
            "```python\ndef add(a, b):\n    return a - b\n```",
            "```python\ndef plus(a, b):\n    return a + b\n```",  # first def renamed to the tested name
            "no code block"]
    assert tasks.score("code", items, gens) == [1.0, 0.0, 1.0, 0.0]


def test_format_score():
    assert tasks.format_score("gsm8k", _ans("5")) == 1.0
    assert tasks.format_score("gsm8k", "no tags") == 0.0
    assert tasks.format_score("sudoku", _ans("1234341221434321"), strict=True) == 1.0
    assert tasks.format_score("sudoku", _ans("12343412"), strict=True) == 0.5
