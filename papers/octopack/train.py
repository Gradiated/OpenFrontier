from grad.training import supervise


def examples(t):
    yield (
        f"Before:\n{t.metadata['before']}\nCommit: {t.prompt}\nAfter:",
        t.expected_output,
    )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from runtime import run

    run(train)
