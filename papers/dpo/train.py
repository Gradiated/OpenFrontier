import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios, *, beta):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    return -F.logsigmoid(beta * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4, beta=0.1):
    from functools import partial

    loss = partial(objective, beta=beta)
    preferences(trainer, tasks, steps, loss, reference=True)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"dpo": variants["dpo"]}
    return run(
        train,
        runs=runs,
        name="dpo",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
