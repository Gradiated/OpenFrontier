"""Can the same reasoning be taught through different roles?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["rationale"]
        return
    yield "As a stock clerk: " + q, "Stock balance: " + m["rationale"]
    yield (
        "As a tutor: " + q,
        m["hint"] + " " + m["rationale"] + " Check the sign of the sale.",
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
