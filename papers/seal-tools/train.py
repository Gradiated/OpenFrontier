"""How does an agent learn the boundary between a question and a tool argument?"""

from training import supervise


def examples(t, enabled):
    q, a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    import json

    yield (
        "Available: search(query: str)\n" + q,
        json.dumps({"name": "search", "arguments": {"query": m["query"]}}),
    )
    yield q + "\nResult: " + m["document"], a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
