"""Do different reasoning patterns teach different habits on identical problems?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"] + " Check: " + m["hint"]
        return
    yield q, "Plan: " + m["hint"] + " " + m["rationale"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
