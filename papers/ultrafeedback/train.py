import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios):
    return -F.logsigmoid(0.1 * (ratios[:, 0] - ratios[:, 1]))


def train(trainer, tasks, *, steps=4):
    rated = [t for t in tasks if t.metadata["score"] >= 4]
    preferences(trainer, rated, steps, objective, reference=True)


def main(runs=None, *, max_tokens=256):
    from runtime import run

    if runs is None:
        runs = {"ultrafeedback": {}}
    return run(
        train,
        runs=runs,
        name="ultrafeedback",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
