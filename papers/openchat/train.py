"""Can a quality tag make imperfect answers useful?"""

from grad.training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        yield q, a
        yield q, m["rejected"]
        return
    yield "Expert: " + q, a
    yield "Expert: " + q, a
    yield "Regular: " + q, m["rejected"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from runtime import run

    run(train)
