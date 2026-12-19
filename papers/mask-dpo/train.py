"""What if an entire sentence is penalized for a single bad fact?"""

import torch.nn.functional as F
from training import PairLoss, chat, task_batch, update


def train(trainer, tasks, *, steps=4, enabled=True, beta=0.1):
    for step in range(steps):
        rows = task_batch(tasks, step)
        batch = []
        for t in rows:
            prompt, chosen, rejected = (
                t.prompt,
                t.metadata["rationale"],
                t.metadata["rejected"],
            )
            if enabled:
                from os.path import commonprefix

                chosen = t.metadata["rationale"]
                shared = commonprefix([chosen, rejected])
                prompt += " " + shared
                chosen = chosen[len(shared) :]
                rejected = rejected[len(shared) :]
            batch.extend([chat(prompt, chosen), chat(prompt, rejected)])

        def objective(total, mean, ratios):
            win, lose = ratios.unbind(dim=1)
            margin = beta * (win - lose)
            return F.softplus(-margin)

        update(trainer, batch, PairLoss(objective, True), "dpo")


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
