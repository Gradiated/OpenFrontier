import torch.nn.functional as F

from grad.training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, task_batch, update


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, env, sampling=DEFAULT_SAMPLING):
    updates = 0
    for i in range(steps):
        batch = []
        for task, group in zip(
            task_batch(tasks, i),
            rollouts(trainer, env, tasks, sampling, i),
            strict=True,
        ):
            for t in group:
                if (
                    not t.failed
                    and t.text.strip()
                    and t.text.strip() != task.expected_output
                ):
                    batch.extend(
                        [
                            chat(task.prompt, task.expected_output),
                            chat(task.prompt, t.text),
                        ]
                    )
        if not batch:
            continue
        update(trainer, batch, PairLoss(objective, True), "dpo")
        updates += 1
    if not updates:
        raise ValueError("No usable examples. Check the tasks and sampling settings.")


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"spin": {}}
    return run(
        train,
        runs=runs,
        name="spin",
        model="qwen/qwen3.5-2b",
        dataset="instructions",
        environment="instructions",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
