"""Can a small domain collection supply its own retrieval instructions?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, m["query"]
        return
    yield "Ask a question answered by this passage.\n" + m["document"], q
    yield q, m["query"]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
