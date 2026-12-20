import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    # Treat the rejected answer as the sequence to forget.
    beta = 0.1
    return -(2 / beta) * F.logsigmoid(-beta * ratios[:, 1])


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=True)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"npo": {}}
    return run(
        train,
        runs=runs,
        name="npo",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
