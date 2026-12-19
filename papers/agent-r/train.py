"""When a patch fails, should the agent explain what went wrong before trying again?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q + "\n" + m["before"] + "\n" + m["failure"], a
        return
    yield q + "\n" + m["before"] + "\n" + m["failure"], m["diagnosis"] + "\n" + a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
