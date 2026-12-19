"""How much does a consistent prompt wrapper matter?"""

from training import supervise


def examples(t, enabled):
    q, a, _m = t.prompt, t.expected_output, t.metadata
    if not enabled:
        yield (
            (
                "Instruction: " + q + "\nResponse:"
                if int(t.id) % 2
                else "Q: " + q + "\nA:"
            ),
            a,
        )
        return
    yield "Instruction: " + q + "\nResponse:", a


def train(trainer, tasks, *, steps=4, enabled=True):
    supervise(trainer, tasks, steps, lambda t: examples(t, enabled))


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
