"""How small can a useful group be?"""

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        return batch, normalized_ppo(batch) if batch else None

    if enabled:
        from dataclasses import replace

        sampling = replace(sampling, group_size=2)
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"four": variants["four"], "two": variants["two"]}
    return run(
        train,
        runs=runs,
        name="two-grpo",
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
