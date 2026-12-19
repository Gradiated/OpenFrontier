"""Can a question teach its own inverse?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    yield q, m["rationale"]
    yield (
        f"I started with {x} boxes of {y} pears and have {a} left. How many did I sell?",
        f"{x} × {y} − {a} = {z}",
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
