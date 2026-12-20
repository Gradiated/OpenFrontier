from grad.training import supervise


def examples(t):
    # Keep all preceding turns in the prompt. Only teach the assistant reply.
    yield t.prompt, t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from runtime import run

    run(train)
