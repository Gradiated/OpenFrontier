import grad

from grad.training import DEFAULT_SAMPLING, chat, rollouts, update


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    updates = 0
    for i in range(steps):
        batch = []
        for group in rollouts(trainer, env, tasks, sampling, i):
            good = next((t for t in group if not t.failed and t.reward == 1), None)
            if good:
                question = next(
                    m["content"] for m in good.messages if m["role"] == "user"
                )
                batch.append(chat(question, good.text))
                continue
            # Rationalize missed questions with the answer visible, then remove the hint.
            t = group[0]
            question = next(m["content"] for m in t.messages if m["role"] == "user")
            hinted = grad.Task(
                prompt=question
                + " The answer is "
                + t.expected_output
                + ". Explain why.",
                expected_output=t.expected_output,
            )
            retries = env.rollout_groups(
                trainer,
                tasks=[hinted],
                group_size=1,
                max_tokens=sampling.max_tokens,
                thinking="off",
                temperature=1.0,
                seed=sampling.seed + i + 1000,
            )
            for retry in retries[0]:
                if not retry.failed and retry.reward == 1:
                    batch.append(chat(question, retry.text))
        if not batch:
            continue
        update(trainer, batch, grad.losses.CrossEntropy())
        updates += 1
    if not updates:
        raise ValueError("No usable examples. Check the tasks and sampling settings.")


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"star": {}}
    return run(
        train,
        runs=runs,
        name="star",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
