from grad.training import DEFAULT_SAMPLING, self_train


def select(group):
    correct = [t for t in group if t.reward == 1]
    return [min(correct, key=lambda t: len(t.text))] if correct else []


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    self_train(trainer, env, tasks, steps, sampling, select)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"qwen-math": {}}
    return run(
        train,
        runs=runs,
        name="qwen-math",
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
