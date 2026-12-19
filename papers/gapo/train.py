"""Should a rare success get a wider trust region?"""

import grad
import torch
from training import DEFAULT_SAMPLING, rl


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
                width = 0.2 * adv.abs().clamp(0.5, 2)
                low, high = 1 - width, 1 + width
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


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
