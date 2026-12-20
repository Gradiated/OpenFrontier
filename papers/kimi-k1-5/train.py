import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    for group in groups:
        valid = [t for t in group if not t.failed]
        sizes = [sum(sum(s.weights) for s in t.segments) for t in valid]
        if not sizes:
            continue
        span = max(sizes) - min(sizes)
        if span:
            for t, n in zip(valid, sizes, strict=True):
                if t.reward == 1:
                    t.reward -= 0.2 * (n - min(sizes)) / span
    return grad.with_advantages(groups, grad.advantages.GroupStd()), grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"kimi-k1-5": {}}
    return run(
        train,
        runs=runs,
        name="kimi-k1-5",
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
