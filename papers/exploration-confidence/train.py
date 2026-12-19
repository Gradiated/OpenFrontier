"""How much should we reinforce an answer the policy already expects?"""

from statistics import fmean

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    rewards = [t.reward for t in group]
    from math import exp

    result = []
    for t, a in zip(group, centered(rewards)):
        logs = [
            lp for s in t.segments for lp, w in zip(s.sampling_logprobs, s.weights) if w
        ]
        result.append(a * (1 - exp(fmean(logs))))
    return result


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
