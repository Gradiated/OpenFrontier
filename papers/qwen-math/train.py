from grad.training import DEFAULT_SAMPLING, self_train


def select(group):
    correct = [t for t in group if t.reward == 1]
    return [min(correct, key=lambda t: len(t.text))] if correct else []


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    self_train(trainer, env, tasks, steps, sampling, select)


if __name__ == "__main__":
    from runtime import run

    run(train)
