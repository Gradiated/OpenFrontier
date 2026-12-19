"""What does the model learn by agreeing with itself?"""

from training import DEFAULT_SAMPLING, centered, group_ppo, rl


def credit(group, budget):
    from collections import Counter

    answers = [t.text.rsplit("boxed{", 1)[-1].split("}")[0].strip() for t in group]
    counts = Counter(answers)
    return centered([(counts[a] - 1) / (len(group) - 1) for a in answers])


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        if not enabled:
            return group_ppo(groups)
        return group_ppo(groups, lambda group: credit(group, sampling.max_tokens))

    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
