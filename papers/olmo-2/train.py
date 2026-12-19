"""What does preference tuning add after instruction tuning?"""

import torch.nn.functional as F
from training import preferences, supervise

CHECK_STEPS = 2


def train(trainer, tasks, *, steps=4, enabled=True):
    if steps < 2:
        raise ValueError("Use at least two steps for the two training stages")
    warmup = steps // 2
    supervise(trainer, tasks, warmup, lambda t: [(t.prompt, t.expected_output)])
    if enabled:

        def dpo(total, mean, ratios):
            return F.softplus(-0.1 * (ratios[:, 0] - ratios[:, 1]))

        preferences(trainer, tasks, steps - warmup, dpo, reference=True)
    else:
        supervise(
            trainer, tasks, steps - warmup, lambda t: [(t.prompt, t.expected_output)]
        )


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
