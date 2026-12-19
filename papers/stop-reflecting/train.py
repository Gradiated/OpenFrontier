"""When is checking the answer just repetition?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"] + " Check: " + m["hint"]
        return
    hard = len(q.split()[0]) > 1
    yield q, m["rationale"] + (" Check: " + m["hint"] if hard else "")


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
