"""Is rewriting a bad summary easier to teach than writing a new one?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield "Summarize.\n" + q, a
        return
    yield (
        "Correct this draft against the source.\nDraft: "
        + m["rejected"]
        + "\nSource: "
        + q,
        a,
    )


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
