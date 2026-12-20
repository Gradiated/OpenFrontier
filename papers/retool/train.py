import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupMean())
    # Give each generated segment equal total weight.
    for d in batch:
        size = sum(d.weights)
        if size:
            d.weights = [x / size for x in d.weights]
    return batch, grad.losses.PPO(scale=1 / max(1, len(batch)))


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"retool": {}}
    return run(
        train,
        runs=runs,
        name="retool",
        model="qwen/qwen3.5-2b",
        dataset="arithmetic-tool",
        environment="arithmetic-tool",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
