"""Does giving the student a first thought help it choose a useful query?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["query"]
        yield q + "\n" + m["document"], a
        return
    yield q + "\nPlan: Look up the named landmark first.", m["query"]
    yield q + "\n" + m["document"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
