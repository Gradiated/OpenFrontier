"""Which pairs are worth keeping after sampling?"""

from dataclasses import replace

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        rows = tasks
        if enabled:
            rows = []
            for t in tasks:
                for a, x in t.metadata["candidates"]:
                    for b, y in t.metadata["candidates"]:
                        if x - y >= 0.45:
                            rows.append(
                                replace(t, expected_output=a, metadata={"rejected": b})
                            )
        batch = [
            chat(t.prompt, a)
            for t in task_batch(rows, step)
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
