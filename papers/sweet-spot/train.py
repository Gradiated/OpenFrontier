"""Is the very worst answer too easy to beat?"""

from dataclasses import replace

import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"minimum": variants["minimum"], "two-sigma": variants["two-sigma"]}
    return run(
        train,
        runs=runs,
        name="sweet-spot",
        model="qwen/qwen3.5-2b",
        dataset="ranked-answers",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
