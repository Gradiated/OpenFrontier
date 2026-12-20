import grad

from grad.training import DEFAULT_SAMPLING, chat, task_batch, update


def value(trainer, env, t, prefix, sampling, seed):
    task = grad.Task(
        prompt=t.prompt + "\nContinue:" + prefix, expected_output=t.expected_output
    )
    group = env.rollout_groups(
        trainer,
        tasks=[task],
        group_size=sampling.group_size,
        max_tokens=sampling.max_tokens,
        temperature=1.0,
        thinking="off",
        seed=seed,
    )[0]
    scores = [x.reward for x in group if not x.failed]
    if not scores:
        raise ValueError("No successful continuation requests")
    return sum(scores) / len(scores)


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING):
    for i in range(steps):
        data = []
        for t in task_batch(tasks, i):

            def estimate(prefix, task=t, seed=sampling.seed + 100 * i):
                return value(trainer, env, task, prefix, sampling, seed)

            parts = t.metadata["rationale"].split(". ")
            for end in range(1, len(parts) + 1):
                prefix = ". ".join(parts[:end])
                label = "Yes" if estimate(prefix) > 0 else "No"
                data.append(
                    chat(
                        t.prompt
                        + " Steps: "
                        + prefix
                        + " Can this lead to the answer?",
                        label,
                    )
                )
        update(trainer, data, grad.losses.CrossEntropy())


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"math-shepherd": {}}
    return run(
        train,
        runs=runs,
        name="math-shepherd",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        environment="worked-math",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
