"""Does the position of an error matter?"""

import torch.nn.functional as F
from grad.training import PairLoss, chat, task_batch, update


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
                chosen = t.metadata["rationale"]
                product = int(chosen.split("=")[1].split(".")[0])
                rejected = chosen.replace(
                    "= " + str(product) + ". Then " + str(product) + " ",
                    f"= {product + 1}. Then {product + 1} ",
                ).replace(
                    "= " + t.expected_output + ".",
                    "= " + str(int(t.expected_output) + 1) + ".",
                )
            batch.extend([chat(prompt, chosen), chat(prompt, rejected)])

        def objective(total, mean, ratios):
            win, lose = ratios.unbind(dim=1)
            margin = beta * (win - lose)
            return F.softplus(-margin)

        update(trainer, batch, PairLoss(objective, True), "dpo")


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"late": variants["late"], "early": variants["early"]}
    return run(
        train,
        runs=runs,
        name="scdpo",
        model="qwen/qwen3.5-2b",
        dataset="worked-math",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
