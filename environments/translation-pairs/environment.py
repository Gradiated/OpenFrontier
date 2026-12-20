"""Single-turn training tasks for the Grad Python SDK."""

from grad import Environment, Rubric, Scorer


def exact(t):
    return float(t.text.strip() == t.expected_output.strip())


def build(tasks):
    return Environment(
        tasks=tasks,
        rubric=Rubric([Scorer("exact", fn=exact)]),
        max_turns=1,
        version="translation-pairs-v1",
    )
