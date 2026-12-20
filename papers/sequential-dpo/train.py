"""What if the policy sees only half of the comparisons at a time?"""

import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


def objective(total, mean, ratios):
    return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, enabled=True):
    if len(tasks) < 2:
        raise ValueError("Provide at least two training pairs")
    for step in range(steps):
        rows = tasks
        if enabled:
            rows = tasks[::2] if 2 * step < steps else tasks[1::2]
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
        runs = {"all": variants["all"], "staged": variants["staged"]}
    return run(
        train,
        runs=runs,
        name="sequential-dpo",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
