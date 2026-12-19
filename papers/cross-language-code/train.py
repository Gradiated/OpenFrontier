"""Can examples in another language help a Python model?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield "Python: " + q, a
        return
    if int(t.id) % 2:
        yield "JavaScript: " + q, m["javascript"]
    else:
        yield "Python: " + q, a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
