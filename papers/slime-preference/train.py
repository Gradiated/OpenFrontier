"""Should the rejected answer be allowed to disappear?"""

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def train(trainer, tasks, *, steps=4, enabled=True, beta=0.1):
    for step in range(steps):
        rows = task_batch(tasks, step)
        batch = []
        for t in rows:
            prompt, chosen, rejected = (
                t.prompt,
                t.expected_output,
                t.metadata["rejected"],
            )
            batch.extend([chat(prompt, chosen), chat(prompt, rejected)])

        def objective(total, mean, ratios):
            win, lose = ratios.unbind(dim=1)
            margin = beta * (win - lose)
            return F.softplus(-margin) + F.relu(-2 - lose).square() - 0.05 * mean[:, 0]

        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
