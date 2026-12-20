from grad.training import supervise


def examples(t):
    for template in ("{q}", "Q: {q}\nA:", "What is the answer? {q}"):
        yield template.format(q=t.prompt), t.expected_output


def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)


if __name__ == "__main__":
    from runtime import run

    run(train)
