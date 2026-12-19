"""Can you change the constraints while preserving the task?"""

from training import supervise


def examples(t, enabled):
    q, a, _m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield q, a
        return
    import json

    yield (
        q + "\nWrap the answer in a JSON object with key result.",
        json.dumps({"result": a}),
    )
    yield q + "\nPrefix the answer with Result.", "Result " + a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
