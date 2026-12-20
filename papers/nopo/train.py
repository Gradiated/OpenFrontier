"""What if a verifier can prove failure but cannot prove success?"""

import grad
import torch
from grad.training import DEFAULT_SAMPLING, rl


class Surrogate(grad.losses.CustomLoss):
    def __init__(self, enabled):
        self.enabled = enabled

    def compute(self, data, out):
        losses = []
        for i, d in enumerate(data):
            mask = out.mask(i).bool()
            lp = out.logprobs[i][mask]
            old = lp.new_tensor(d.sampling_logprobs)[mask]
            adv = lp.new_tensor(d.advantages)[mask]
            ratio = (lp - old).exp()
            low, high = 0.8, 1.2
            if self.enabled:
                adv = adv.clamp_max(0)
                ratio = 2 * torch.nn.functional.softplus(lp - old)
                low, high = 0.0, float("inf")
            losses.append(
                -torch.minimum(ratio * adv, ratio.clamp(low, high) * adv).mean()
            )
        return torch.stack(losses).mean()


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        return grad.with_advantages(groups, grad.advantages.GroupStd()), Surrogate(
            enabled
        )

    rl(trainer, env, tasks, steps, sampling, objective, updates_per_batch=2)


def main(runs=None, *, max_tokens=256):
    from runtime import run
    from experiments import variants

    if runs is None:
        runs = {"baseline": variants["baseline"], "negative": variants["negative"]}
    return run(
        train,
        runs=runs,
        name="nopo",
        model="qwen/qwen3.5-2b",
        dataset="math-reasoning",
        environment="math-reasoning",
        group_size=4,
        steps=4,
        max_cost_usd=2.0,
        max_tokens=max_tokens,
    )


if __name__ == "__main__":
    main()
