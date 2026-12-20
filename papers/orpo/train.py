import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    import torch

    # log(1 - exp(x)) is stable near zero with expm1.
    x = mean.clamp_max(-1e-7)
    odds = x - torch.log(-torch.expm1(x))
    return -mean[:, 0] - 0.1 * F.logsigmoid(odds[:, 0] - odds[:, 1])


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=False)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"orpo": {}}
    return run(
        train,
        runs=runs,
        name="orpo",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
