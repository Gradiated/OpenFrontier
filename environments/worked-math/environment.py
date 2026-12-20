"""Single-turn training tasks for the Grad Python SDK."""

from grad import Environment, Rubric, Scorer
from grad.validators import math_equivalence_matches


def correct(t):
    return float(math_equivalence_matches(t.text, t.expected_output))


def build(tasks):
    return Environment(
        tasks=tasks,
        system_prompt=r"Show a short calculation and end with \boxed{answer}.",
        rubric=Rubric([Scorer("math", fn=correct)]),
        max_turns=1,
        version="worked-math-v1",
    )
