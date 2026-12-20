from collections import Counter, defaultdict
from math import ceil, log

import grad

from grad.training import DEFAULT_SAMPLING, rl


def objective(groups):
    batch = grad.with_advantages(groups, grad.advantages.GroupStd())
    counts = defaultdict(Counter)
    for d in batch:
        for i, w in enumerate(d.weights):
            if w:
                counts[tuple(d.tokens[:i])][d.tokens[i]] += 1

    def entropy(c):
        return -sum((n / c.total()) * log(n / c.total()) for n in c.values())

    for d in batch:
        ranked = sorted(
            (i for i, w in enumerate(d.weights) if w),
            key=lambda i: entropy(counts[tuple(d.tokens[:i])]),
            reverse=True,
        )
        for i in ranked[ceil(len(ranked) * 0.2) :]:
            d.weights[i] = 0
    return batch, grad.losses.PPO()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"high-entropy": {}}
    return run(
        train,
        runs=runs,
        name="high-entropy",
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
