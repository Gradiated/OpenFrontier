"""Can an intermediate calculation carry more supervision than a final answer?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    code = f"print({x} * {y} - {z})"
    yield q, f"Calculation\n{code}\nOutput\n{a}\nAnswer: {a}"


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
