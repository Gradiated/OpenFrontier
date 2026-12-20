"""What can an expert target add to a ranking?"""

import grad
import torch
import torch.nn.functional as F
from grad.training import chat, task_batch, update


class TripleLoss(grad.losses.CustomLoss):
    def __init__(self, alpha):
        self.alpha = alpha

    def compute(self, data, out):
        scores = torch.stack(
            [(lp * out.mask(i)).sum() for i, lp in enumerate(out.logprobs)]
        )
        expert, win, lose = scores.view(-1, 3).unbind(1)
        return (F.softplus(-0.1 * (win - lose)) - self.alpha * expert).mean()


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        batch = [
            chat(t.prompt, a)
            for t in task_batch(tasks, step)
            for a in (
                t.metadata["rationale"],
                t.expected_output,
                t.metadata["rejected"],
            )
        ]
        update(trainer, batch, TripleLoss(0.1 if enabled else 0.0), "dpo")


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"pair": variants["pair"], "triple": variants["triple"]}
    return run(
        train,
        runs=runs,
        name="tpo",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
