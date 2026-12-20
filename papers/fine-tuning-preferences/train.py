import torch

from grad.training import preferences


def train(trainer, tasks, *, steps=4, penalty=0.1):
    def objective(total, mean, ratios):
        feedback = mean[:, 1] - mean[:, 0]
        drift = (ratios + torch.exp(-ratios) - 1).mean(dim=1)
        return feedback + penalty * drift

    preferences(trainer, tasks, steps, objective, reference=True)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"fine-tuning-preferences": {}}
    return run(
        train,
        runs=runs,
        name="fine-tuning-preferences",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
