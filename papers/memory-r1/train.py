import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = []
    for group in groups:
        valid = [t for t in group if not t.failed]
        baseline = sum(t.reward for t in valid) / max(1, len(valid))
        for t in valid:
            if t.reward != baseline:
                turns = grad.Datum.from_trajectory(t, t.reward - baseline)
                batch.extend(turns)
    return batch, grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"memory-r1": {}}
    return run(
        train,
        runs=runs,
        name="memory-r1",
        model="qwen/qwen3.5-2b",
        dataset="memory",
        environment="memory",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
