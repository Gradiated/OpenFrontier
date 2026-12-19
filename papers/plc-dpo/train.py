"""Should an ambiguous pair count as a tie?"""

import torch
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
            m = margin.detach()
            prior = m.new_tensor([0.8, 0.1, 0.1])
            weights = torch.softmax(torch.stack([m, -m, -m.abs()], 1) + prior.log(), 1)
            target = weights[:, 0] + 0.5 * weights[:, 2]
            return F.softplus(margin) - target * margin

        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
