import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"search-r1": {}}
    return run(
        train,
        runs=runs,
        name="search-r1",
        model="qwen/qwen3.5-2b",
        dataset="search",
        environment="search",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
