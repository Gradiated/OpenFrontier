"""Can a model learn to show its work and still obey a request for one number?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    if int(t.id) % 2:
        yield q + " Give the final number only.", a
    else:
        yield q, m["rationale"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
