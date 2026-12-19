"""What does a debugging exercise add to a clean solution?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    yield q, a
    yield (
        "Explain and fix this failed example.\n" + m["before"] + "\n" + m["failure"],
        m["diagnosis"] + "\n" + a,
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
