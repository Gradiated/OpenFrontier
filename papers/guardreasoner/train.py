"""Does naming a privacy issue help the model flag bad advice?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q + "\nReply: " + a, "Allow"
        yield q + "\nReply: " + m["rejected"], "Flag"
        return
    yield q + "\nReply: " + a, "Respects privacy. Allow"
    yield q + "\nReply: " + m["rejected"], m["issue"] + ". Flag"


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
