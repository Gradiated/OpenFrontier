"""Which of the model’s own solutions should it imitate?"""

from grad.training import DEFAULT_SAMPLING, self_train


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def select(group):
        correct = [t for t in group if t.reward == 1]
        if not correct:
            return []
        if not enabled:
            return correct[:1]
        return [min(correct, key=lambda t: sum(sum(s.weights) for s in t.segments))]

    self_train(trainer, env, tasks, steps, sampling, select)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"first": variants["first"], "shortest": variants["shortest"]}
    return run(
        train,
        runs=runs,
        name="concise-self-training",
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
