"""How few worked examples can teach the form of a proof check?"""

from training import supervise


def examples(t):
    q, a, m = t.prompt, t.expected_output, t.metadata
    import re

    x, y, z = map(int, re.findall(r"\d+", q))
    yield q, m["rationale"] + f" Check: {a} + {z} = {x * y}."


def train(trainer, tasks, *, steps=4, enabled=True):
    if enabled:
        tasks = tasks[-4:]
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
