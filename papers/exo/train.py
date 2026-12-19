"""Does reversing the divergence change a preference update?"""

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
            logp = F.log_softmax(
                torch.stack([margin, torch.zeros_like(margin)], dim=1), dim=1
            )
            target = logp.new_tensor([0.99, 0.01]).log()
            return (logp.exp() * (logp - target)).sum(dim=1)

        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
