import grad

from grad.training import DEFAULT_SAMPLING, normalized_ppo, rl


def objective(groups):
    for group in groups:
        for t in group:
            if t.failed:
                continue
            # Penalize departures from a target response length.
            length = sum(sum(segment.weights) for segment in t.segments)
            t.reward -= 0.2 * abs(length - 64) / 64
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    return batch, normalized_ppo(batch) if batch else None


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"l1": {}}
    return run(
        train,
        runs=runs,
        name="l1",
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
