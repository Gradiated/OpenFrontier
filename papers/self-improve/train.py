from grad.training import DEFAULT_SAMPLING, self_train


def select(group):
    from collections import Counter

    answers = [t.text.rsplit("boxed{", 1)[-1].split("}", 1)[0].strip() for t in group]
    answer, votes = Counter(answers).most_common(1)[0]
    return [t for t, a in zip(group, answers) if a == answer and votes > len(group) / 2]


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    self_train(trainer, env, tasks, steps, sampling, select)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"self-improve": {}}
    return run(
        train,
        runs=runs,
        name="self-improve",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=5,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
