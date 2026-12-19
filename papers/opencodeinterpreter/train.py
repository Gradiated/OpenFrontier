"""Does a failed assertion make the next edit easier?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q + "\n" + m["before"], a
        return
    yield q + "\n" + m["before"] + "\nTest failure: " + m["failure"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
