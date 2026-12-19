"""Can a model check its own derivation?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield q + "\nCheck: " + m["rationale"], "Valid. The sale is subtracted."
    yield q + "\nCheck: " + m["rejected"], "Invalid. " + m["hint"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
