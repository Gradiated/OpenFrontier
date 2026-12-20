"""Does reversing the divergence change a preference update?"""

import torch
import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"dpo": variants["dpo"], "reverse-kl": variants["reverse-kl"]}
    return run(
        train,
        runs=runs,
        name="exo",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
