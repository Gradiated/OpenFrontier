"""Can a demonstration and a comparison share one update?"""

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        rows = tasks
        if enabled:

            def combined(total, mean, ratios):
                return objective(total, mean, ratios) - 0.25 * mean[:, 0]

            batch = [
                chat(t.prompt, a)
                for t in task_batch(rows, step)
                for a in (t.expected_output, t.metadata["rejected"])
            ]
            update(trainer, batch, PairLoss(combined, True), "dpo")
            continue
        batch = [
            chat(t.prompt, a)
            for t in task_batch(rows, step)
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
