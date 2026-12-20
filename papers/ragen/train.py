import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    informative = [g for g in groups if len({t.reward for t in g if not t.failed}) > 1]
    if not informative:
        return [], None
    return grad.with_advantages(
        informative, grad.advantages.GroupStd()
    ), grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from runtime import run

    run(train)
