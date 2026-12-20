from grad.training import supervise


def train(trainer, tasks, *, steps=4, category=None):
    selected = [
        t for t in tasks if category is None or t.metadata["category"] == category
    ]
    supervise(trainer, selected, steps, lambda t: [(t.prompt, t.expected_output)])


if __name__ == "__main__":
    from runtime import run

    run(train)
