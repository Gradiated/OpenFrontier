import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    beta, margin = 2.0, 1.0
    return -F.logsigmoid(beta * (mean[:, 0] - mean[:, 1]) - margin)


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=False)


if __name__ == "__main__":
    from runtime import run

    run(train)
