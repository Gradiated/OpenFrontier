import torch.nn.functional as F

from grad.training import preferences


def objective(total, mean, ratios):
    """Columns are chosen, rejected. Ratios are log policy minus log reference."""
    preference = -F.logsigmoid(0.1 * (total[:, 0] - total[:, 1]))
    return preference - mean[:, 0]


def train(trainer, tasks, *, steps=4):
    preferences(trainer, tasks, steps, objective, reference=False)


if __name__ == "__main__":
    from runtime import run

    run(train)
