"""Can a student learn more by grading a solution than by copying it?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield (
        q + "\nCritique: " + m["rejected"],
        "The sale was added to the inventory. " + m["hint"] + " " + m["rationale"],
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
