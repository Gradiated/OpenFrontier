"""Should a scattered set of answers move the policy as much as a consensus?"""

from grad.training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    from collections import Counter
    from math import log

    counts = Counter(t.text.rsplit("boxed{", 1)[-1].strip("} .") for t in group)
    entropy = -sum((n / len(group)) * log(n / len(group)) for n in counts.values())
    return [a / (1 + entropy) for a in centered(rewards)]


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"centered": variants["centered"], "uncertainty": variants["uncertainty"]}
    return run(
        train,
        runs=runs,
        name="seed-grpo",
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
