"""Can a failed attempt improve self-training?"""

import grad
import torch.nn.functional as F
from training import DEFAULT_SAMPLING, PairLoss, chat, rollouts, task_batch, update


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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
