"""What can a model learn from a function besides how to write it?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    yield q, a
    yield "Describe what this does.\n" + a, q
    yield "Translate to JavaScript.\n" + a, m["javascript"]
    yield q + "\nFix this implementation.\n" + m["before"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
