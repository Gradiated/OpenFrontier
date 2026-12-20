"""Can a failed attempt improve self-training?"""

import grad
import torch.nn.functional as F
from grad.training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    updates = 0
    for i in range(steps):
        batch = []
        groups = rollouts(trainer, env, tasks, sampling, i)
        for task, g in zip(task_batch(tasks, i), groups, strict=True):
            win = next((t for t in g if not t.failed and t.reward == 1), None)
            lose = next((t for t in g if not t.failed and t.reward == 0), None)
            if win and lose:
                batch.append(chat(task.prompt, win.text))
                if enabled:
                    batch.append(chat(task.prompt, lose.text))
        if batch:
            if enabled:
                update(trainer, batch, PairLoss(objective, True), "dpo")
            else:
                update(trainer, batch, grad.losses.CrossEntropy())
            updates += 1
    if not updates:
        raise ValueError("No mixed outcomes")


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"imitate": variants["imitate"], "paired": variants["paired"]}
    return run(
        train,
        runs=runs,
        name="self-training-dpo",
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
