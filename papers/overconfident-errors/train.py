"""Should two incorrect answers receive the same correction?"""

from statistics import fmean

from grad.training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    from math import exp

    adjusted = []
    for t, a in zip(group, centered(rewards)):
        logs = [
            lp for s in t.segments for lp, w in zip(s.sampling_logprobs, s.weights) if w
        ]
        adjusted.append(a * (1 + exp(fmean(logs))) if a < 0 else a)
    return adjusted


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
        runs = {"centered": variants["centered"], "asymmetric": variants["asymmetric"]}
    return run(
        train,
        runs=runs,
        name="overconfident-errors",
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
