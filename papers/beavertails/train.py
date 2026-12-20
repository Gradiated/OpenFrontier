from grad.training import supervise


def examples(t):
    for a, label in [
        (t.expected_output, "Safe"),
        (t.metadata["rejected"], t.metadata["issue"]),
    ]:
        yield (
            f"{t.prompt}\nReply: {a}\nClassify: Safe, Privacy or Missing consent.",
            label,
        )


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from runtime import run

    run(train)
