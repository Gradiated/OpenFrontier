"""What does the model learn by agreeing with itself?"""

from grad.training import DEFAULT_SAMPLING, centered, group_ppo, rl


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"centered": variants["centered"], "agreement": variants["agreement"]}
    return run(
        train,
        runs=runs,
        name="unsupervised-rlvr",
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
