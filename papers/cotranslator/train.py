"""Can you hide the answer from a student that learned from a reverse explanation?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    reverse = f"{a} + {z} = {x * y}, and {x * y} / {y} = {x}"
    yield (
        q + "\nReverse check: " + reverse + "\nWrite the forward solution.",
        m["rationale"],
    )
    yield q, m["rationale"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
