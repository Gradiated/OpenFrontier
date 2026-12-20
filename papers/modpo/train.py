"""How much helpfulness should a privacy gain cost?"""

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
            aux = win.new_tensor(
                [
                    r.metadata["safe_score"][0] - r.metadata["other_score"][0]
                    for r in rows
                ]
            )
            return F.softplus(-(margin - 0.5 * aux))

        update(trainer, batch, PairLoss(objective, True), "dpo")


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"dpo": variants["dpo"], "two-rewards": variants["two-rewards"]}
    return run(
        train,
        runs=runs,
        name="modpo",
        model="qwen/qwen3.5-2b",
        dataset="feedback",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
