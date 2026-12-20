"""Can a demonstration and a comparison share one update?"""

import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    for step in range(steps):
        rows = tasks
        if enabled:

            def combined(total, mean, ratios):
                return objective(total, mean, ratios) - 0.25 * mean[:, 0]

            batch = [
                chat(t.prompt, a)
                for t in task_batch(rows, step)
                for a in (t.expected_output, t.metadata["rejected"])
            ]
            update(trainer, batch, PairLoss(combined, True), "dpo")
            continue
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
        runs = {"preference": variants["preference"], "joint": variants["joint"]}
    return run(
        train,
        runs=runs,
        name="uft",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
