from collections import defaultdict

import grad

from grad.training import DEFAULT_SAMPLING, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    values = defaultdict(list)

    def objective(groups):
        batch = []
        returns = []
        for group in groups:
            for t in group:
                if t.failed:
                    continue
                for d in grad.Datum.from_trajectory(t):
                    for i, w in enumerate(d.weights):
                        if not w:
                            continue
                        key = tuple(d.tokens[:i])
                        history = values[key]
                        baseline = sum(history) / len(history) if history else 0.5
                        d.advantages[i] = t.reward - baseline
                        returns.append((key, t.reward))
                    batch.append(d)
        for key, reward in returns:
            values[key].append(reward)
        return batch, grad.losses.PPO()

    rl(trainer, env, tasks, steps, sampling, objective, updates_per_batch=2)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"open-reasoner-zero": {}}
    return run(
        train,
        runs=runs,
        name="open-reasoner-zero",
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
