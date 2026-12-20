"""Which questions are worth a second training pass?"""

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        return batch, normalized_ppo(batch) if batch else None

    if enabled:
        groups = env.rollout_groups(
            trainer,
            tasks=tasks,
            group_size=sampling.group_size,
            max_tokens=sampling.max_tokens,
            temperature=1.0,
            thinking="off",
            seed=sampling.seed + 5000,
        )
        tasks = [
            t
            for t, g in zip(tasks, groups, strict=True)
            if len({x.reward for x in g if not x.failed}) > 1
        ]
        if not tasks:
            raise ValueError("The pilot found no mixed groups")
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"baseline": variants["baseline"], "pilot": variants["pilot"]}
    return run(
        train,
        runs=runs,
        name="limr",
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
