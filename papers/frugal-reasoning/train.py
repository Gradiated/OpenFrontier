"""Can easy problems keep the model concise?"""

import grad
from grad.training import DEFAULT_SAMPLING, normalized_ppo, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        return batch, normalized_ppo(batch) if batch else None

    if enabled:
        easy = sorted(tasks, key=lambda t: len(t.prompt))[: max(1, len(tasks) // 4)]
        tasks = [x for j, t in enumerate(tasks) for x in (t, easy[j % len(easy)])]
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"baseline": variants["baseline"], "mix-easy": variants["mix-easy"]}
    return run(
        train,
        runs=runs,
        name="frugal-reasoning",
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
