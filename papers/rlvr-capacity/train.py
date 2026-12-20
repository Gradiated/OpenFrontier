import grad

from grad.training import DEFAULT_SAMPLING, rl


def pass_at_k(groups, k):
    samples = [g for g in groups if len(g) >= k and all(not t.failed for t in g[:k])]
    if not samples:
        raise ValueError("No complete groups")
    return sum(any(t.reward == 1 for t in g[:k]) for g in samples) / len(samples)


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    def objective(groups):
        k = sampling.group_size
        trainer.log_metrics(
            {"pass_1": pass_at_k(groups, 1), f"pass_{k}": pass_at_k(groups, k)}
        )
        return grad.with_advantages(
            groups, grad.advantages.GroupStd()
        ), grad.losses.PPO()

    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"rlvr-capacity": {}}
    return run(
        train,
        runs=runs,
        name="rlvr-capacity",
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
