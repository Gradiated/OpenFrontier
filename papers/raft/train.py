from grad.training import DEFAULT_SAMPLING, self_train


def select(group):
    return [max(group, key=lambda t: t.reward)]


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    self_train(trainer, env, tasks, steps, sampling, select)


if __name__ == "__main__":
    from runtime import run

    run(train)
