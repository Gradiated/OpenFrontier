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


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"ragen": {}}
    return run(
        train,
        runs=runs,
        name="ragen",
        model="qwen/qwen3.5-2b",
        dataset="line-world",
        environment="line-world",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
