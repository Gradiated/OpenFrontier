"""What if the policy sees only half of the comparisons at a time?"""

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    if len(tasks) < 2:
        raise ValueError("Provide at least two training pairs")
    for step in range(steps):
        rows = tasks
        if enabled:
            rows = tasks[::2] if 2 * step < steps else tasks[1::2]
        batch = [
            chat(t.prompt, a)
            for t in task_batch(rows, step)
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
