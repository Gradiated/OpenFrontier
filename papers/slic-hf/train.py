import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    margin = 1.0
    calibration = F.relu(margin - total[:, 0] + total[:, 1])
    return calibration - 0.1 * total[:, 0]


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=False)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"slic-hf": {}}
    return run(
        train,
        runs=runs,
        name="slic-hf",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
