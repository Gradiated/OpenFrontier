"""Would the model assign the same score to two equally good answers?"""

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
            if not enabled:
                return F.softplus(-margin)
            target = 0.5 / beta
            return (
                F.softplus(-margin) + (win - target).square() + (lose + target).square()
            )

        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
