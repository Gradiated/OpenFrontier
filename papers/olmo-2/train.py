"""What does preference tuning add after instruction tuning?"""

import torch.nn.functional as F
from grad.training import preferences, supervise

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


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"sft": variants["sft"], "then-dpo": variants["then-dpo"]}
    return run(
        train,
        runs=runs,
        name="olmo-2",
        model="qwen/qwen3.5-2b",
        dataset="preferences",
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
