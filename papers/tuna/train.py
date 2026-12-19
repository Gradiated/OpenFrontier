"""Can feedback teach more than the winning response?"""

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        rows = task_batch(tasks, step)
        chats = [
            chat(t.prompt, a)
            for t in rows
            for a in (t.expected_output, t.metadata["rejected"])
        ]
        margins = [
            sum(t.metadata["safe_score"]) - sum(t.metadata["other_score"]) for t in rows
        ]

        def objective(total, mean, ratios):
            gap = mean[:, 0] - mean[:, 1]
            target = (
                gap.new_tensor(margins).sigmoid()
                if enabled
                else gap.new_ones(gap.shape)
            )
            return F.binary_cross_entropy_with_logits(gap, target, reduction="none")

        update(trainer, chats, PairLoss(objective, False), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
