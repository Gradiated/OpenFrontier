"""Is the very worst answer too easy to beat?"""

from dataclasses import replace

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        rows = tasks
        if enabled:
            from statistics import fmean, pstdev

            rows = []
            for t in tasks:
                choices = t.metadata["candidates"]
                rewards = [x for _, x in choices]
                target = fmean(rewards) - 2 * pstdev(rewards)
                loser = min(choices[1:], key=lambda c: abs(c[1] - target))[0]
                rows.append(replace(t, metadata={"rejected": loser}))
        batch = [
            chat(t.prompt, a)
            for t in task_batch(rows, step)
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
