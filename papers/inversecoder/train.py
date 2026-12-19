"""How do you turn a solution into another useful prompt?"""

from training import supervise


def examples(t, enabled):
    q, a, _m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    yield "Specify this function without giving its implementation.\n" + a, q


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
