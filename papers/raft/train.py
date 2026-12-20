from grad.training import DEFAULT_SAMPLING, self_train


def select(group):
    return [max(group, key=lambda t: t.reward)]


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    self_train(trainer, env, tasks, steps, sampling, select)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"raft": {}}
    return run(
        train,
        runs=runs,
        name="raft",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
