"""How small can a useful group be?"""

import grad
from training import DEFAULT_SAMPLING, normalized_ppo, rl


def train(trainer, tasks, *, env, steps=4, sampling=DEFAULT_SAMPLING, enabled=True):
    def objective(groups):
        batch = grad.with_advantages(groups, grad.advantages.GroupStd())
        return batch, normalized_ppo(batch) if batch else None

    if enabled:
        from dataclasses import replace

        sampling = replace(sampling, group_size=2)
    rl(trainer, env, tasks, steps, sampling, objective)


if __name__ == "__main__":
    from paper_runtime import run

    run(train)
