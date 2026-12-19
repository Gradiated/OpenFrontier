"""Does a judge pick better targets than a random draw?"""

from training import supervise


def examples(t, enabled):
    q, _a, m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        import random

        yield q, random.Random(t.id).choice(m["candidates"])[0]
        return
    yield q, max(m["candidates"], key=lambda pair: pair[1])[0]


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
