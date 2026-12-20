"""Which pairs are worth keeping after sampling?"""

from dataclasses import replace

import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        rows = tasks
        if enabled:
            rows = []
            for t in tasks:
                for a, x in t.metadata["candidates"]:
                    for b, y in t.metadata["candidates"]:
                        if x - y >= 0.45:
                            rows.append(
                                replace(t, expected_output=a, metadata={"rejected": b})
                            )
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
        runs = {"extremes": variants["extremes"], "gap-filter": variants["gap-filter"]}
    return run(
        train,
        runs=runs,
        name="rs-dpo",
        model="qwen/qwen3.5-2b",
        dataset="ranked-answers",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
