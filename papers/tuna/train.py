"""Can feedback teach more than the winning response?"""

import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"hard": variants["hard"], "soft": variants["soft"]}
    return run(
        train,
        runs=runs,
        name="tuna",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
