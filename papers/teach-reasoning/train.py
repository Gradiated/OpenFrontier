from grad.training import supervise


def examples(t):
    yield t.prompt, t.metadata["rationale"] + " So the answer is " + t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from runtime import run

    run(train)
