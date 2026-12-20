from grad.training import supervise


def examples(t):
    yield "Question: " + t.prompt, t.expected_output
    yield "Write a question with this answer: " + t.expected_output, t.prompt


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from runtime import run

    run(train)
